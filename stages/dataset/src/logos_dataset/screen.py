"""The screening of the primary table: what to ask the table operation ``screening``, and how its
answer becomes the published findings.

The prelude screens the table before any outcome is known, so every column counts as a measurement.
``refresh`` screens it again once the question map or the outcome names columns: the checks that
relate columns to each other then stop reading the values of the outcomes."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from typing import Any

from logos_contract import TableCall, TableRecipe
from logos_contract.handoff_dataset import MIXED_UNIT, NEAR_COPY, SCALE_SHIFT, UNIT_BREAK, Finding
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace
from logos_tables.screening.registry import MASK_ONLY_CHECKS
from logos_tables.split import EXPLORATION, PART_NAMES

from logos_dataset import gaps, tables
from logos_dataset.card import after_recipe
from logos_dataset.finding_text import sentence
from logos_dataset.settings import DatasetSettings
from logos_dataset.workspace import (
    PRIMARY,
    anomalies_of,
    columns_of,
    declared_outcomes,
    dictionary_of,
    outcome_column,
    put,
    put_anomalies,
    put_findings,
    question_rows,
    survey_design,
)

#: The name of the derived object of the stage that records the screening (``mapping.SCREENING``).
DERIVED = "screening"
#: Every finding of this module has an id that starts so; a new screening replaces them all.
PREFIX = "screen:"
#: The workspace object of the checks that could not judge; None until a screening has answered.
SKIPPED_CHECKS = "skipped_checks"
#: The workspace object of the checks that read a group and found nothing: a reading, not a gap.
READ_CLEAR = "read_clear"
#: The workspace object that names what the last answered screening read; None when none answered.
SCREENED_INPUTS = "screened_inputs"
#: The workspace object of the columns the last recorded screening read as numbers.
SCREENED_NUMBERS = "screened_numbers"
#: What ``SCREENED_INPUTS`` starts with while a screening is due; what the last screening read
#: follows it, so a screening of the very same inputs is not done again.
_DUE = "due:"
#: The ``check_id`` of the skipped check that stands for a screening that could not run at all.
WHOLE = "screening"
#: The anomalies of measurement that the ``missingness`` answer finds: no screening looks for them.
MEASUREMENT_ANOMALIES = (NEAR_COPY, SCALE_SHIFT, UNIT_BREAK, MIXED_UNIT)
_ANOMALIES_WITHHELD = "the output firewall withheld the missingness answer"
_NOT_RUN_GAP = "The screening could not run"
_CHECK_GAP = "The screening check "
_NO_SCREENING = "the answer holds no screening"
_RUNNER_FAILED = "RUNNER_FAILED"  # the code of ``local.run_job`` for a job that failed
_RUNNER_STOPPED = "the runner could not compute the screening"
_NOT_ANSWERED = "no runner answered the screening"
_MISSING_ANOMALY = "missing:"
_MISSING_MODEL = "missing_model"
_CONFIRMED_CODES = "set_missing_codes"  # the recipe step that confirms a missing code of a column
#: The arguments of the operation that are settings of the same name.
_SAME_NAME = (
    "min_cell",
    "max_levels",
    "ordinal_max_levels",
    "missing_pattern_share",
    "co_missing_jaccard",
    "gated_open_min",
    "gated_share_min",
    "gated_chance_max",
    "completers_min_effect",
    "completers_max_columns",
    "break_off_core_fill",
    "break_off_tail_share",
    "break_off_min_columns",
    "break_off_share_min",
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
    "sparse_level_thin_rows",
    "sparse_level_thin_even_ratio",
    "sparse_level_thin_share",
    "mixed_type_min_share",
    "long_text_ratio",
    "long_text_min_chars",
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
#: The kinds of column whose values hold several answers or free text: they name no group of rows.
NOT_GROUP_KINDS = ("multi_response", "free_text")
#: The reasons a data card records. The others are the ordinary answer of a table a check does not
#: apply to, such as a table with no missing cell.
_CARD_REASONS = ("check_failed", "not_finite", "not_estimable")


def screening_call(
    settings: DatasetSettings,
    numeric: list[str],
    dates: list[str],
    identifiers: list[str],
    missing_codes: Mapping[str, Sequence[str]],
    outcomes: Sequence[str] = (),
    positivity: Sequence[dict[str, Any]] = (),
    bounds: Mapping[str, list[float]] | None = None,
    not_groups: Sequence[str] = (),
    no_value_names: Sequence[str] = (),
    question_columns: Sequence[str] = (),
    rows: Mapping[str, Any] | None = None,
    earlier: Mapping[str, Sequence[str]] | None = None,
    groupings: Sequence[str] = (),
) -> TableCall:
    """The call of the operation, with its thresholds from ``settings``. ``no_value_names`` are the
    columns whose values may not leave: no check names one of their levels. With ``rows`` the
    checks that read an outcome beside other columns read those rows only. ``earlier`` lists, for
    an outcome, the columns that measure the same thing before it."""
    return tables.call(
        "screening",
        numeric=numeric,
        dates=dates,
        identifiers=identifiers,
        not_groups=list(not_groups),
        groupings=list(groupings),
        missing_codes={column: list(codes) for column, codes in missing_codes.items()},
        outcomes=list(outcomes),
        earlier={outcome: list(columns) for outcome, columns in (earlier or {}).items()},
        positivity=list(positivity),
        bounds=dict(bounds or {}),
        no_value_names=list(no_value_names),
        question_columns=list(question_columns),
        rows=None if rows is None else dict(rows),
        missing_share_max=settings.high_missing,
        leakage_association=settings.leakage_threshold,
        order_unconfirmed_association=settings.order_unconfirmed_threshold,
        max_columns=settings.numeric_compare_max,
        threads=settings.screening_threads,
        **{name: getattr(settings, name) for name in _SAME_NAME},
    )


def read_as_numbers(variables: Sequence[Mapping[str, Any]]) -> list[str]:
    """The columns the checks read as numbers: stored as numbers and not a nominal code. The number
    of a code names a group and has no size, so the ends of a scale, far values, rounding or a
    linear combination say nothing about it: the checks read it as a category."""
    return [v["name"] for v in variables if v["type"] == "numeric" and v["measure"] != "nominal"]


def groupings_of(ws: Workspace) -> list[str]:
    """The columns someone stated group rows: those of the source attributes (the agent's reading
    until confirmed) and the cluster the researcher named in the survey design. None is guessed
    from a name or from the values."""
    stated = (ws.get("source_attributes") or {}).get("groupings") or []
    cluster = survey_design(ws).get("cluster")
    return list(dict.fromkeys([*stated, *([cluster] if cluster else [])]))


def earlier_columns(ws: Workspace, outcomes: Sequence[str]) -> dict[str, list[str]]:
    """For each outcome, the columns of its series with a smaller stated occasion: the columns
    someone stated measure the same quantity earlier. The order is the stated occasion only; the
    position in the file, a name or the way a column was made says nothing, so a column without
    a series and an occasion has none."""
    order = columns_of(ws)
    rows = {r["column"]: r for r in dictionary_of(ws)}

    def place(column: str) -> tuple[str, int] | None:
        row = rows.get(column) or {}
        series, occasion = str(row.get("series") or "").strip(), row.get("occasion")
        if column in order and series and isinstance(occasion, int) and occasion >= 1:
            return series, occasion
        return None

    found: dict[str, list[str]] = {}
    for outcome in outcomes:
        here = place(outcome)
        if here is None:
            continue
        before = [
            c
            for c in order
            if c != outcome and (there := place(c)) and there[0] == here[0] and there[1] < here[1]
        ]
        if before:
            found[outcome] = before
    return found


def exploration_rows(ws: Workspace) -> dict[str, Any] | None:
    """The exploration part of the stored split as the ``Rows`` of an operation, so the checks that
    relate a column to an outcome see the exploration rows only; None while no split is stored.
    The outcomes are the ones the split was drawn with: the draw tells the copies by them, so any
    other list gives other rows."""
    split = tables.run_split(ws)
    return None if split is None else {**split, "parts": [PART_NAMES[EXPLORATION]]}


def no_value_names(variables: Sequence[Mapping[str, Any]]) -> list[str]:
    """The columns whose values may not leave the table: an identifier, free text, or a column
    that looks like personal data."""
    return [
        v["name"]
        for v in variables
        if v.get("kind") in ("identifier", "free_text") or "possible_pii" in v.get("flags", [])
    ]


def finding_id(check_id: str, columns: list[str], statistic: str | None = None) -> str:
    """One id per check, list of columns and statistic: the list is written as JSON, so that no
    column name can make two lists read alike. A check that finds both ends of a scale on one column
    (``floor_ceiling``) gives two findings of that column, told apart by their statistic."""
    named = f"{PREFIX}{check_id}:{json.dumps(columns, ensure_ascii=False)}"
    return named if statistic is None else f"{named}:{statistic}"


def _finding(
    entry: dict[str, Any],
    outcomes: Sequence[str] = (),
    floor_ceiling_share: float | None = None,
    value_rows: Sequence[str] = (),
) -> Finding:
    """The finding of ``entry``. With ``value_rows`` (the parts of the split the screening read
    values on) the text says which rows a check that reads values was computed on; a check that
    reads only empty cells counts them on every row."""
    statistic = (entry.get("statistic") or {}).get("name")
    named = finding_id(entry["check_id"], entry["columns"], statistic)
    text = sentence(entry, outcomes, floor_ceiling_share)
    if value_rows and entry["check_id"] not in MASK_ONLY_CHECKS:
        text += f" Computed on the {' and '.join(value_rows)} rows of the split only."
    return Finding(id=named, text=text, **entry)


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
    outcomes = declared_outcomes(ws)
    share = ws.ctx.settings.floor_ceiling_share
    value_rows = screened.get("value_rows") or []
    put_findings(
        ws,
        [gaps.with_reading(ws, _finding(e, outcomes, share, value_rows)) for e in found],
        drop_prefix=PREFIX,
    )
    put_anomalies(
        ws,
        [_missing_anomaly(e) for e in found if e["check_id"] == _MISSING_MODEL],
        drop_prefix=_MISSING_ANOMALY,
    )
    skipped = [_not_run(reason)] if reason is not None else screened["not_applicable"]
    kept = [s for s in ws.get(SKIPPED_CHECKS) or [] if s["check_id"] in MEASUREMENT_ANOMALIES]
    put(ws, SKIPPED_CHECKS, [*skipped, *kept], Actor.code)
    put(ws, READ_CLEAR, screened.get("read_clear", []), Actor.code)
    _put_card_gap(ws, card_gaps(answer))


def note_unchecked_anomalies(ws: Workspace) -> None:
    """Say that the anomalies of measurement were not looked for: the output firewall withheld the
    answer that finds them, and no finding of them then means nothing. A later screening keeps
    these entries, because it does not look for these anomalies either."""
    unchecked = [
        {"check_id": name, "columns": [], "reason": _ANOMALIES_WITHHELD}
        for name in MEASUREMENT_ANOMALIES
    ]
    put(ws, SKIPPED_CHECKS, [*(ws.get(SKIPPED_CHECKS) or []), *unchecked], Actor.code)


def note_uncompared(ws: Workspace, columns: list[str], reason: str) -> None:
    """Say that the anomalies of measurement were not looked for in ``columns``: no finding of
    them there then means nothing. A later screening keeps these entries."""
    unchecked = [
        {"check_id": name, "columns": columns, "reason": reason} for name in MEASUREMENT_ANOMALIES
    ]
    put(ws, SKIPPED_CHECKS, [*(ws.get(SKIPPED_CHECKS) or []), *unchecked], Actor.code)


def _put_card_gap(ws: Workspace, gap: list[str]) -> None:
    """The gaps of a screening on the data card (``card_gaps``): those of an earlier screening go,
    those of this screening stay once."""
    card = ws.get("data_card")
    if not card:
        return
    kept = [g for g in card["gaps"] if not g.startswith((_NOT_RUN_GAP, _CHECK_GAP))]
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
        f"{_CHECK_GAP}{s['check_id']} reached no conclusion on "
        f"{', '.join(s['columns']) or 'this table'} ({s['reason']})."
        for s in answer["screening"]["not_applicable"]
        if s["reason"] in _CARD_REASONS
    ]


def _steps(ws: Workspace) -> list[dict[str, Any]]:
    return list((ws.get("cleaning_recipe") or {}).get("steps", []))


def _declared_codes(ws: Workspace, present: set[str]) -> dict[str, list[str]]:
    """The missing codes of each column: those of its file, without a word the recipe keeps as an
    answer, and those a recipe step confirmed."""
    card = after_recipe(ws.get("data_card") or {}, _steps(ws))
    codes: dict[str, list[str]] = {
        v["name"]: list(v["missing_values"])
        for v in card.get("variables", [])
        if v["missing_values"] and v["name"] in present
    }
    for step in _steps(ws):
        if step["kind"] == _CONFIRMED_CODES and step["column"] in present:
            codes[step["column"]] = list(
                dict.fromkeys([*codes.get(step["column"], []), *step["codes"]])
            )
    return codes


#: The marks of a range whose bounds are the scale that is screened. A model says a range is the
#: file's as easily as its own, so only the researcher's confirmation counts: the assistant's
#: reading is a proposal, and so is a codebook's rule until the researcher confirms it.
_SCALE_MARKS = ("researcher",)


def declared_bounds(data_checks: dict[str, Any] | None) -> dict[str, list[float]]:
    """The two bounds of each column whose range the researcher confirmed."""
    bounds: dict[str, list[float]] = {}
    for check in (data_checks or {}).get("checks", []):
        low, high = check["params"].get("min"), check["params"].get("max")
        if (
            check["kind"] == "range"
            and check.get("source_mark") in _SCALE_MARKS
            and low is not None
            and high is not None
        ):
            bounds[check["columns"][0]] = [float(low), float(high)]
    return bounds


def defer(ws: Workspace) -> None:
    """Leave the next screening to ``settle``: the question or the outcome changed, and a tool that
    follows may change them again. The findings stay as they were until ``settle`` replaces them,
    and the record of what was screened says that a screening is due."""
    if not is_due(ws):
        put(ws, SCREENED_INPUTS, f"{_DUE}{ws.get(SCREENED_INPUTS) or ''}", Actor.code)


def is_due(ws: Workspace) -> bool:
    """Whether ``defer`` left a screening for ``settle``."""
    return str(ws.get(SCREENED_INPUTS) or "").startswith(_DUE)


def _last_read(ws: Workspace) -> str | None:
    """What the last answered screening read, whether or not another one is due."""
    held = str(ws.get(SCREENED_INPUTS) or "").removeprefix(_DUE)
    return held or None


#: The screening of the prelude while it runs next to the first description of the columns, by
#: run. It is a future of the answer and the columns it read as numbers; ``settle`` joins it and
#: records it.
_BACKGROUND: dict[str, tuple[Future[dict[str, Any]], list[str]]] = {}
#: The workspace object that holds True from the prelude until its screening is recorded, so a run
#: that restarted before that screens again.
BACKGROUND_PENDING = "screening_pending"


def start_background(ws: Workspace, compute: Any, numbers: Sequence[str]) -> None:
    """Run ``compute`` (the screening answer of the prelude, which reads ``numbers`` as numbers) on
    a thread now and leave its record to ``settle``: the description of the columns, which does not
    read the findings, runs at the same time."""
    future: Future[dict[str, Any]] = Future()

    def run() -> None:
        try:
            future.set_result(compute())
        except BaseException as exc:  # noqa: BLE001 - the joining thread raises it
            future.set_exception(exc)

    _BACKGROUND[_slot(ws)] = (future, list(numbers))
    put(ws, BACKGROUND_PENDING, True, Actor.code)
    threading.Thread(target=run, name="prelude-screening", daemon=True).start()


def _slot(ws: Workspace) -> str:
    """The key of a run's screening: its run id, so a run never joins another run's thread."""
    return str(ws.ctx.run_id)


def _join_background(ctx: RunContext, ws: Workspace, may_wait: bool) -> bool:
    """Record the screening that ran next to the description of the columns. It is left alone
    while it still runs and ``may_wait`` is true. When a restart lost the thread, or the thread
    ended in an error (a pause of the run, a runner that failed), it is screened again here; the
    mark that it waits is cleared only once a screening is recorded, so no error forgets it.
    True when nothing is left to join."""
    if not ws.get(BACKGROUND_PENDING):
        return True
    future, numbers = _BACKGROUND.get(_slot(ws)) or (None, [])
    if future is not None and may_wait and not future.done():
        return False
    _BACKGROUND.pop(_slot(ws), None)
    answer = None
    if future is not None:
        try:
            answer = future.result()
        except BaseException:  # noqa: BLE001 - screened again below, where the error can surface
            answer = None
    if answer is None:
        refresh(ctx, ws)
    else:
        record(ws, answer)
        put(ws, SCREENED_NUMBERS, numbers, Actor.code)
    put(ws, BACKGROUND_PENDING, False, Actor.code)
    return True


def _card_numbers(ws: Workspace) -> list[str]:
    """The columns of the table the recipe leaves that a screening now reads as numbers."""
    present = set(columns_of(ws))
    variables = (ws.get("data_card") or {}).get("variables", [])
    return read_as_numbers([v for v in variables if v["name"] in present])


#: The anomalies that read the values of a column as amounts: far values, a near copy, a shift of
#: scale or of unit. They say nothing about a nominal code.
_AMOUNT_READINGS = ("extreme_values", NEAR_COPY, SCALE_SHIFT, UNIT_BREAK, MIXED_UNIT)


def _withdraw_code_readings(ws: Workspace) -> None:
    """Withdraw each anomaly that read a column the card now reads as a nominal code as amounts.
    The prelude finds them before the columns are described, from the values alone. One that a
    recipe step, a plan requirement or a reason to leave it as it is cites stays: a decision stands
    on it."""
    present = set(columns_of(ws))
    codes = {
        v["name"]
        for v in (ws.get("data_card") or {}).get("variables", [])
        if v["name"] in present and v["type"] == "numeric" and v["measure"] == "nominal"
    }
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    cited = (
        {s.get("cites") for s in steps}
        | {p.get("anomaly_id") for p in ws.get("plan_requirements") or []}
        | {w.get("cites") for w in ws.get("check_waivers") or []}
    )
    gone = {
        a["id"]
        for a in anomalies_of(ws)
        if a["kind"] in _AMOUNT_READINGS
        and codes & set(a.get("columns") or [])
        and a["id"] not in cited
    }
    if not gone:
        return
    with ws.exclusive():
        put(ws, "anomalies", [a for a in anomalies_of(ws) if a["id"] not in gone], Actor.code)
        kept = [f for f in ws.get("findings") or [] if f["id"] not in gone]
        put(ws, "findings", kept, Actor.code)


def _numbers_moved(ws: Workspace) -> bool:
    """Whether the card now reads other columns as numbers than the last screening did: the
    description or the agent read a column of numbers as a nominal code, or back."""
    read = ws.get(SCREENED_NUMBERS)
    return read is not None and set(read) != set(_card_numbers(ws))


def settle(ctx: RunContext, ws: Workspace, may_wait: bool = False) -> None:
    """Do the screening that ``defer`` left; nothing when none is due, or while no outcome is
    chosen: choosing one changes what is screened, so this screening would be done twice. The
    screening of the prelude is recorded here too; with ``may_wait`` it stays out while it still
    runs. A screening that read a column as numbers that the card now reads as a nominal code, or
    the other way, is done again at once: its findings read the column wrongly, and so do the
    anomalies that read a code as amounts."""
    if not _join_background(ctx, ws, may_wait):
        return
    moved = _numbers_moved(ws)
    if moved:
        _withdraw_code_readings(ws)
    if (is_due(ws) and outcome_column(ws)) or moved:
        refresh(ctx, ws)


def refresh(ctx: RunContext, ws: Workspace) -> None:
    """Screen the table the recipe leaves again with the outcomes and exposures of the question
    map. Names are kept only when the table has them: a name the question map holds but the table
    lacks is left out."""
    present = set(columns_of(ws))
    rows = question_rows(ws)

    def named(kind: str) -> list[str]:
        return [r["column"] for r in rows if r["kind"] == kind and r["column"] in present]

    outcomes = declared_outcomes(ws)
    covariates = [c for c in dict.fromkeys(named("covariate")) if c not in outcomes]
    # an exposure that is also an outcome is asked too: the check, blind to its values, names it
    positivity = [
        {"exposure": exposure, "covariates": covariates}
        for exposure in dict.fromkeys(named("exposure"))
    ]
    # the types on the data card are those the profile read; the agent edits the dictionary's. Its
    # measures are the latest reading of the columns: the description's or the agent's
    variables = [v for v in ws.get("data_card")["variables"] if v["name"] in present]
    call = screening_call(
        ctx.settings,
        read_as_numbers(variables),
        [v["name"] for v in variables if v["type"] == "date"],
        [c for c in (ws.get("identifiers") or {}).get(PRIMARY, []) if c in present],
        _declared_codes(ws, present),
        outcomes,
        positivity,
        {c: b for c, b in declared_bounds(ws.get("data_checks")).items() if c in present},
        [v["name"] for v in variables if v.get("kind") in NOT_GROUP_KINDS],
        no_value_names(variables),
        # a column that only says who the question is about is a filter: the kinds of its empty
        # cells ask for no analysis, so the answer to who the question is about screens nothing
        list(
            dict.fromkeys(
                r["column"] for r in rows if r["column"] in present and r["kind"] != "population"
            )
        ),
        exploration_rows(ws),
        earlier_columns(ws, outcomes),
        [c for c in groupings_of(ws) if c in present],
    )
    inputs = _inputs(call, ws)
    if _last_read(ws) == inputs:  # the same inputs give the same findings
        put(ws, SCREENED_INPUTS, inputs, Actor.code)
        put(ws, SCREENED_NUMBERS, call.args["numeric"], Actor.code)
        return
    recipe = TableRecipe(steps=_steps(ws), checks=(ws.get("data_checks") or {}).get("checks", []))
    try:
        (answer,) = tables.answered(ctx, ws, PRIMARY, [call], recipe)
    except StepError as error:
        # the question or the outcome is already stored, so the findings of the last screening,
        # which may have read an outcome as a measurement, must not outlive it, whatever stopped
        # this one. The output firewall of a runner ends the job as a failed job, and the stage
        # goes on; a runner that is away or holds another file stops the step after the record.
        record(ws, {"error": _RUNNER_STOPPED if error.code == _RUNNER_FAILED else _NOT_ANSWERED})
        put(ws, SCREENED_INPUTS, None, Actor.code)
        put(ws, SCREENED_NUMBERS, None, Actor.code)  # no reading stands to be screened again
        if error.code != _RUNNER_FAILED:
            raise
        return
    record(ws, answer)
    put(ws, SCREENED_INPUTS, inputs if not_run_reason(answer) is None else None, Actor.code)
    put(ws, SCREENED_NUMBERS, call.args["numeric"], Actor.code)


def _inputs(call: TableCall, ws: Workspace) -> str:
    """What the findings of a screening depend on: the call, with its columns and thresholds, and
    the table the recipe leaves. A recipe that changes no cell leaves the same table."""
    table = (ws.get("cleaning_recipe") or {}).get("hash")
    text = json.dumps([call.model_dump(mode="json"), table], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()
