"""What the data host releases to the diagnosis: one ``relations`` answer per program, asked in
one table job, and the release log that lists every answer.

A release holds the distribution of each program variable within the program's population, the
count of complete rows and the rank correlations among the variables that are not an outcome of
any hypothesis. Nothing that relates a variable to an outcome is ever asked, because that relation
is the result the plan has to leave open.

Which rows. With a split, a release reads only the rows outside the confirmation part, so no
answer, however many populations are asked, holds a confirmation row. Without a split every row is
read, so a release carries no population at all: two answers over two populations, or one against
the marginal, would subtract into the relation between the filter and the outcome. The program's
filters then apply to the rows of the twin, as they apply to the real rows later. Such a release
also counts the complete rows those filters keep: a count holds no value of the outcome, and the
dry run of the execution stage reads the same count later. A filter on an exposure is never sent,
with or without a split: the outcome within the rows it keeps is the relation the plan leaves open.
The program applies it to the rows of the twin."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.twin import release_kind
from logos_contract import PLATFORM_DATASET, JobRequest, TableAsk, TableCall, TableRecipe
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.jobs import TableOp
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace
from logos_engine.table_jobs import FrameCache, JobWords, run_job, table_answers
from logos_tables.firewall import answer_screened
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import TableError, read_dataset
from logos_tables.recipe import kept_words
from logos_tables.split import split_copy_rule
from logos_tables.tiers import tier_of

from logos_experiment_design import programs
from logos_experiment_design.families import MANY_LEVEL_EXPOSURE, RECODING, TWO_LEVEL_EXPOSURE
from logos_experiment_design.problem_words import say
from logos_experiment_design.workspace import (
    hypotheses_of,
    limits_of,
    mapping,
    no_split,
    put,
    release_log,
    short_list,
    shown_levels,
    split_of,
    variables_of,
)

RELATIONS = "relations"
_START_RUNNER = (
    "Start the runner on the machine that holds the file (logos-runner run), then run the "
    "diagnosis again."
)
_REGISTER_AGAIN = (
    "The file changed after it was registered. Register it again with logos-runner add, then "
    "start a new run with it."
)
_PLATFORM_FILE_CHANGED = (
    "The dataset file of this run is not the file the snapshot was built from, or the run holds no "
    "file. Register the dataset again, then start a new run with it."
)
#: The keys of a data check that the table operations read.
_CHECK_KEYS = ("id", "kind", "columns", "params", "source_mark")
_WORDS = JobWords(
    start_runner=_START_RUNNER,
    register_again=_REGISTER_AGAIN,
    failed="The data host could not compute the release",
)
#: The Platform files held in memory at once, by run and file hash.
_frames: FrameCache[pd.DataFrame] = FrameCache(2)


def outcomes_of_all(ws: Workspace) -> set[str]:
    """The outcome variables of every hypothesis: no aggregate relates anything to them."""
    return {name for h in hypotheses_of(ws) for name in h["outcome"]}


def exposures_of_all(ws: Workspace) -> set[str]:
    """The exposure variables of every hypothesis."""
    return {name for h in hypotheses_of(ws) for name in h["exposure"] or []}


def sent_filters(ws: Workspace, program: dict[str, Any]) -> list[dict[str, Any]]:
    """The population filters of ``program`` that a release may carry: every filter but one on an
    exposure of a hypothesis. The outcome within the rows an exposure filter keeps is a relation
    between the two, which the data host refuses before unseal; the program applies such a filter
    to the rows of the twin instead, whose exposure follows its released distribution."""
    exposures = exposures_of_all(ws)
    return [f for f in program.get("population") or [] if f["variable"] not in exposures]


def analysis_columns(program: dict[str, Any], known: Any) -> list[str]:
    """The variables the analysis itself reads (not those only a filter reads)."""
    produced = programs.produced_names(program, known)
    names = [
        *(program.get("outcome") or []),
        *(program.get("exposure") or []),
        *(program.get("covariates") or []),
        *(v for t in program.get("transforms") or [] for v in t["variables"]),
    ]
    return list(dict.fromkeys(n for n in names if n not in produced))


def released_parts(ws: Workspace) -> list[str]:
    """The parts of the split a release reads: every part but the confirmation part; none when the
    run has no split."""
    if no_split(ws):
        return []
    return sorted(p for p in split_of(ws).get("fractions") or {} if p != "confirmation")


def _primary_source(ws: Workspace) -> dict[str, Any]:
    return next(
        (s for s in (ws.get("snapshot") or {}).get("sources", []) if s.get("role") == "primary"),
        {},
    )


def rows_arg(ws: Workspace) -> dict[str, Any] | None:
    """The ``rows`` argument that keeps a release off the confirmation rows: the split of the
    primary file (its sha256 is the seed the dataset stage split with) and the parts to read.
    A split by unit adds the ``unit_column`` it kept whole, and the ``outcomes`` the split left out
    when it told the copies come too, so the rows are the rows the dataset stage drew. ``None`` when
    the run has no split: such a release reads every row."""
    if no_split(ws):
        return None
    split = split_of(ws)
    unit = split.get("unit_column") if split.get("method") == "by_unit" else None
    return {
        "seed_sha256": _primary_source(ws).get("sha256"),
        "fractions": dict(split["fractions"]),
        "parts": released_parts(ws),
        "copy_rule": split_copy_rule(split),
        **({"unit_column": unit} if unit else {}),
        **({"outcomes": list(split["outcomes"])} if split.get("outcomes") else {}),
    }


def with_rows(ws: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """``args`` with the ``rows`` argument when the run has a split."""
    rows = rows_arg(ws)
    return args if rows is None else {**args, "rows": rows}


def exposure_fit(
    program: dict[str, Any], related: list[str], known: dict[str, Any]
) -> dict[str, Any]:
    """The ``exposure_fit`` argument that has the data host state how much of the exposure its
    covariates explain: the fit of a numeric exposure on the covariates of the program, all of them
    among ``related``, so no outcome is read. Empty when the program has no such fit."""
    exposure = program.get("exposure") or []
    covariates = [c for c in program.get("covariates") or [] if c in related and c not in exposure]
    if len(exposure) != 1 or exposure[0] not in related or not covariates:
        return {}
    if known[exposure[0]].get("type") != "numeric":
        return {}
    return {"exposure_fit": {"exposure": exposure[0], "covariates": covariates}}


def relations_args(ws: Workspace, program: dict[str, Any]) -> dict[str, Any]:
    """The arguments of the ``relations`` call that releases what a twin of ``program`` needs."""
    known = variables_of(ws)
    limits = limits_of(ws)
    columns = programs.read_columns(program, known)
    # the columns a row rule reads (a value every design must have, an earlier measure): released
    # so the estimate can leave out the rows they name, and read by nothing else
    extra = [
        *(program.get("complete_on") or []),
        *(n for r in program.get("drop_rows") or [] for n in (r["variable"], *r["when_above"])),
    ]
    columns += [n for n in dict.fromkeys(extra) if n in known and n not in columns]
    analysed = set(analysis_columns(program, known))
    outcomes = outcomes_of_all(ws)
    filters = [
        {"variable": f["variable"], "levels": f["levels"], "min": f["min"], "max": f["max"]}
        for f in sent_filters(ws, program)
    ]
    unsplit = no_split(ws)
    related = [n for n in columns if n in analysed and n not in outcomes]
    args = {
        "columns": [
            {
                "name": name,
                "kind": release_kind(known[name]),
                "levels": [],
                "missing": list(known[name].get("missing_values") or []),
            }
            for name in columns
        ],
        "related": related,
        **exposure_fit(program, related, known),
        "population": [] if unsplit else filters,
        **({"complete_within": filters} if unsplit and filters else {}),
        "min_cell": limits.min_cell,
        "max_levels": limits.max_levels,
    }
    return with_rows(ws, args)


def levels_args(ws: Workspace, name: str) -> dict[str, Any]:
    """The arguments of the ``relations`` call that releases the level labels of one column: its
    own marginal, no population, no related column. It reads the same rows as the diagnosis
    releases, so a level it shows is a level of the twin."""
    known = variables_of(ws)
    args = {
        "columns": [
            {
                "name": name,
                "kind": "categorical",
                "levels": [],
                "missing": list(known[name].get("missing_values") or []),
            }
        ],
        "related": [],
        "population": [],
        "min_cell": limits_of(ws).min_cell,
        "max_levels": limits_of(ws).max_levels,
    }
    return with_rows(ws, args)


def unit_icc_args(ws: Workspace, name: str, unit: str) -> dict[str, Any]:
    """The arguments of the ``unit_icc`` call for the column ``name`` and the column ``unit`` that
    names the units, over the rows a release may read. It names no other column."""
    row = variables_of(ws)[name]
    args = {
        "column": {
            "name": name,
            "kind": release_kind(row),
            "levels": [],
            "missing": list(row.get("missing_values") or []),
        },
        "unit": unit,
        "max_levels": limits_of(ws).max_levels,
    }
    return with_rows(ws, args)


def sha256_of(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def spread_args(ws: Workspace, name: str) -> dict[str, Any]:
    """The arguments of the ``relations`` call that releases the spread of one numeric column: its
    own marginal over the rows every release reads, no population, no related column."""
    return {**levels_args(ws, name), "columns": [_numeric_column(ws, name)]}


def _numeric_column(ws: Workspace, name: str) -> dict[str, Any]:
    """A numeric column as a spread reads it: the dictionary's missing values and the codes a
    program of the plan reads as missing in it (a 0 the researcher called no grade), so the spread
    is that of the values a test reads and not one widened by a code."""
    codes: list[Any] = list(variables_of(ws)[name].get("missing_values") or [])
    for program in mapping(ws, "programs").values():
        for rule in (program or {}).get("missing_codes") or []:
            if rule.get("variable") == name:
                codes += [c for c in rule.get("codes") or [] if c not in codes]
    return {"name": name, "kind": "numeric", "levels": [], "missing": codes}


def released_sd(ws: Workspace, name: str) -> float | None:
    """The standard deviation of ``name`` that the marginal release of its spread holds; None when
    that release was not made or the column had too few rows to show one."""
    entry = find_release(ws, spread_args(ws, name))
    if entry is None:
        return None
    column = (mapping(ws, "release_answers").get(entry["id"]) or {}).get("columns", {}).get(name)
    spread = (column or {}).get("sd")
    return float(spread) if spread is not None and spread > 0 else None


def tail_ratio(column: dict[str, Any]) -> float | None:
    """The 1st-to-99th percentile range over the interquartile range of a released numeric
    column; None when the release holds no spread to compare."""
    quantiles = column.get("quantiles") or {}
    if column.get("kind") != "numeric" or not quantiles.get("levels"):
        return None
    low, q1, q3, high = np.interp(
        [0.01, 0.25, 0.75, 0.99], quantiles["levels"], quantiles["values"]
    )
    return float((high - low) / (q3 - q1)) if q3 > q1 else None


def released_tail_ratio(ws: Workspace, name: str) -> float | None:
    """The tail ratio of ``name`` that the marginal release of its spread holds; None when that
    release was not made or holds no quantiles."""
    entry = find_release(ws, spread_args(ws, name))
    if entry is None:
        return None
    column = (mapping(ws, "release_answers").get(entry["id"]) or {}).get("columns", {}).get(name)
    return tail_ratio(column or {})


def released_iqr(ws: Workspace, name: str) -> float | None:
    """The interquartile range of ``name`` that the marginal release of its spread holds; None
    when that release was not made or holds no quantiles to tell."""
    entry = find_release(ws, spread_args(ws, name))
    if entry is None:
        return None
    column = (mapping(ws, "release_answers").get(entry["id"]) or {}).get("columns", {}).get(name)
    quantiles = (column or {}).get("quantiles") or {}
    if (column or {}).get("kind") != "numeric" or not quantiles.get("levels"):
        return None
    q1, q3 = np.interp([0.25, 0.75], quantiles["levels"], quantiles["values"])
    return float(q3 - q1) if q3 > q1 else None


def released_quantile(ws: Workspace, name: str, level: int) -> float | None:
    """The value at percent ``level`` (1 to 99) of ``name`` that the marginal release of its spread
    holds; None when that release was not made or shows no quantiles."""
    entry = find_release(ws, spread_args(ws, name))
    if entry is None:
        return None
    column = (mapping(ws, "release_answers").get(entry["id"]) or {}).get("columns", {}).get(name)
    quantiles = (column or {}).get("quantiles") or {}
    points = dict(zip(quantiles.get("levels") or [], quantiles.get("values") or [], strict=False))
    value = points.get(round(level / 100, 2))
    return float(value) if value is not None else None


def find_release(ws: Workspace, args: dict[str, Any]) -> dict[str, Any] | None:
    """An earlier release with identical arguments."""
    wanted = sha256_of(args)
    return next((r for r in release_log(ws) if r["args_sha256"] == wanted), None)


def answer_of(ws: Workspace, release_id: str) -> dict[str, Any]:
    return mapping(ws, "release_answers")[release_id]


def twin_answer(ws: Workspace, release_id: str, outcomes: list[str]) -> dict[str, Any]:
    """The answer of a release as a twin reads it: an outcome the release does not give is drawn
    from the range or the labels the data checks and the dictionary state, never from its values
    (``twin.synthetic_outcomes``); the answer then lists it under ``synthetic``."""
    from logos_analysis import twin  # noqa: PLC0415

    return twin.synthetic_outcomes(
        answer_of(ws, release_id),
        outcomes,
        ws.get("variables") or [],
        (ws.get("snapshot") or {}).get("data_checks") or [],
    )


# -- the table job ------------------------------------------------------------------------------


def dataset_info(ctx: RunContext, ws: Workspace) -> dict[str, Any]:
    """The dataset the job reads: the Platform's facts, else the snapshot's primary source."""
    info = dict(ctx.params.get("dataset") or {})
    primary = _primary_source(ws)
    return {
        "dataset_version_id": info.get("dataset_version_id") or primary.get("dataset_version_id"),
        "sha256": info.get("sha256") or primary.get("sha256"),
        "filename": info.get("original_filename") or primary.get("filename"),
    }


def cleaning_recipe(ws: Workspace) -> TableRecipe | None:
    """The cleaning recipe of the snapshot with the checks its steps may cite; None when it has no
    step."""
    snapshot = ws.get("snapshot") or {}
    steps = list((snapshot.get("cleaning_recipe") or {}).get("steps") or [])
    if not steps:
        return None
    checks = [
        {k: c[k] for k in _CHECK_KEYS if k in c}
        for c in snapshot.get("data_checks", [])
        if "origin" in c
    ]
    return TableRecipe(steps=steps, checks=checks)


def _platform_frame(ctx: RunContext, ws: Workspace, ask: TableAsk) -> pd.DataFrame | None:
    """The table of the snapshot's primary source when the Platform sent its file to this run (an
    input whose hash is the source's), read once per run; None when the file stays elsewhere."""
    sha256 = _primary_source(ws).get("sha256")
    held = next(
        (
            i
            for i in ctx.inputs
            if i.ref.schema_id == PLATFORM_DATASET and sha256 and i.ref.sha256 == sha256
        ),
        None,
    )
    if held is None:
        return None

    def read() -> pd.DataFrame:
        try:
            return read_dataset(held.path, ask.filename, ask.max_unpacked_bytes).frame
        except TableError as exc:
            raise StepError(
                "VALIDATION_ERROR", f"The dataset file could not be read: {exc}"
            ) from None

    return _frames.get((ctx.run_id, sha256), read)


def _platform_stored(ctx: RunContext) -> bool:
    """Whether the Platform stores the dataset: the run names that storage or, when it names none,
    it holds a file the Platform sent. A local dataset may hold a validation file of the Platform,
    so a named storage decides."""
    storage = (ctx.params.get("dataset") or {}).get("storage")
    if storage:
        return storage == "platform"
    return any(i.ref.schema_id == PLATFORM_DATASET for i in ctx.inputs)


def _role_pairs(ws: Workspace) -> list[tuple[str | None, str | None]]:
    """The (outcome, exposure) pairs of the hypotheses of the plan, each once; one empty pair when
    the plan has no hypothesis yet."""
    pairs = {
        (outcome, exposure)
        for h in hypotheses_of(ws)
        for outcome in h["outcome"]
        for exposure in h["exposure"] or [None]
    }
    return sorted(pairs, key=str) or [(None, None)]


def grouped_by_roles(
    ws: Workspace, op: TableOp, calls: list[dict[str, Any]]
) -> dict[tuple[str | None, str | None], list[int]]:
    """The positions of ``calls`` grouped by the pair of roles under which each call reads the most
    of an outcome, the first such pair on a tie: a call is refused before unseal when it breaks the
    rule under any pair of the plan, so it travels with the pair it breaks it for."""
    pairs = _role_pairs(ws)
    groups: dict[tuple[str | None, str | None], list[int]] = {}
    for position, args in enumerate(calls):
        call = TableCall(op=op, args=args)
        pair = max(pairs, key=lambda p: tier_of(call, *p))  # max keeps the first of equals
        groups.setdefault(pair, []).append(position)
    return groups


def ask(
    ctx: RunContext, ws: Workspace, calls: list[dict[str, Any]], op: TableOp = RELATIONS
) -> tuple[str, list[dict[str, Any]]]:
    """One table job per pair of roles with a call of ``op`` (``relations`` unless named) per
    element of ``calls`` that belongs to the pair: the id of the jobs and the answers, in the order
    of ``calls``. A file the Platform sent is answered in the engine, any other as a runner job.
    The run is never unsealed here, so a call that reads an outcome with another column is refused
    in its answer. Raises ``StepError`` when a job did not finish."""
    info = dataset_info(ctx, ws)
    if not info["dataset_version_id"] or not info["sha256"]:
        raise StepError("DATASET_MISSING", "The run names no dataset to release aggregates from.")
    answers: list[dict[str, Any] | None] = [None] * len(calls)
    ids: list[str] = []
    for (outcome, exposure), positions in grouped_by_roles(ws, op, calls).items():
        table = TableAsk(
            filename=info["filename"] or "dataset",
            recipe=cleaning_recipe(ws),
            calls=[TableCall(op=op, args=calls[i]) for i in positions],
            outcome=outcome,
            exposure=exposure,
        )
        request = JobRequest(
            kind="table",
            dataset_version_id=info["dataset_version_id"],
            snapshot_sha256=info["sha256"],
            table=table,
        )
        ids.append(sha256_of(request.model_dump(mode="json", by_alias=True)))
        for position, found in zip(positions, _answers(ctx, ws, request, table), strict=True):
            answers[position] = found
    job_id = "job-" + (ids[0] if len(ids) == 1 else sha256_of(ids))[:16]
    return job_id, [a for a in answers if a is not None]


def _answers(
    ctx: RunContext, ws: Workspace, request: JobRequest, table: TableAsk
) -> list[dict[str, Any]]:
    """The answers of one table job, in the order of its calls."""
    frame = _platform_frame(ctx, ws, table)
    if frame is not None:
        # the answers pass the output firewall of the runner before any model sees them
        return answer_screened(
            as_missing(stored(frame), kept_words(table.recipe.steps) if table.recipe else None),
            table,
        )
    if _platform_stored(ctx):
        # a Platform-stored file has no runner: a file that is not the source's will not change
        # by waiting
        raise StepError("DATASET_CHANGED", _PLATFORM_FILE_CHANGED)
    result = run_job(ctx, request, int(ctx.settings.table_job_timeout_seconds), _WORDS)
    return table_answers(result, len(table.calls), _WORDS)


def release_missing(ctx: RunContext, ws: Workspace, calls: list[dict[str, Any]]) -> str | None:
    """Release, in one table job, the calls no earlier release has; log each answer. The reason it
    failed, or None."""
    missing: dict[str, dict[str, Any]] = {}
    for args in calls:
        if find_release(ws, args) is None:
            missing.setdefault(sha256_of(args), args)
    if not missing:
        return None
    try:
        job_id, answers = ask(ctx, ws, list(missing.values()))
    except StepError as exc:
        return str(exc)
    for args, answer in zip(missing.values(), answers, strict=True):
        if "error" in answer:
            names = ", ".join(c["name"] for c in args["columns"][:4])
            return f"the data host released nothing for {names}: {answer['error']}"
    for args, answer in zip(missing.values(), answers, strict=True):
        log_release(ws, job_id, args, answer)
    return None


def level_problems(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """The reference level, event level and population levels of ``program`` that are not a
    released label of their variable; the variable's labels are named. A variable whose labels
    were never released asks for ``show_levels``. A column a transform makes has no labels."""
    known = variables_of(ws)
    made = programs.produced_names(program, known)
    exposure, outcome = (
        (program.get("exposure") or [None])[0],
        (program.get("outcome") or [None])[0],
    )
    wanted: list[tuple[str, str, list[str]]] = []
    if program.get("reference_level") is not None and exposure:
        wanted.append((exposure, "reference_level", [program["reference_level"]]))
    if (
        program.get("event_level") is not None
        and outcome
        and not programs.binarizes_outcome(program)
    ):
        wanted.append((outcome, "event_level", [program["event_level"]]))
    wanted += [
        (f["variable"], "population levels", list(f["levels"]))
        for f in program.get("population") or []
        if f.get("levels")
    ]
    found: list[str] = []
    for variable, field, labels in wanted:
        if variable not in made and variable in known:
            found += label_problems(ws, hid, variable, field, labels)
    return found or empty_row_problems(hid, program) or exposure_level_problems(ws, hid, program)


def empty_row_problems(hid: str, program: dict[str, Any]) -> list[str]:
    """The filters of one column that no row can meet together: every filter holds at once, so two
    level sets that share no label, or ranges that do not overlap, keep nothing."""
    by_column: dict[str, list[dict[str, Any]]] = {}
    for item in program.get("population") or []:
        by_column.setdefault(item["variable"], []).append(item)
    found = []
    for column, filters in by_column.items():
        kept = [{str(x).strip() for x in f["levels"]} for f in filters if f.get("levels")]
        lows = [f["min"] for f in filters if f.get("min") is not None]
        highs = [f["max"] for f in filters if f.get("max") is not None]
        if (kept and not set.intersection(*kept)) or (lows and highs and max(lows) > min(highs)):
            found.append(say("population_filters_empty", hid=hid, column=column))
    return found


def exposure_level_problems(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """The program's family needs two exposure levels (or three or more) and the levels the rows
    keep are not that many. The levels are the released labels of the exposure that the population
    filters on it keep; a recoding transform that writes the exposure in place changes them, so it
    is not judged."""
    family, exposure = program.get("family"), (program.get("exposure") or [None])[0]
    known = variables_of(ws)
    row = known.get(exposure) or {}
    two = family in {f.value for f in TWO_LEVEL_EXPOSURE}
    many = family in {f.value for f in MANY_LEVEL_EXPOSURE}
    if (
        not (two or many)
        or (row.get("type") == "numeric" and row.get("measure") in NUMERIC_MEASURES)
        or exposure in programs.produced_names(program, known)
    ):
        return []
    if any(
        t["kind"] in RECODING and exposure in t["variables"] and t.get("into") in (None, exposure)
        for t in program.get("transforms") or []
    ):
        return []
    column = shown_levels(ws, exposure)
    if column is None:
        return [say("exposure_levels_unknown", hid=hid, family=family, quoted=repr(exposure))]
    shown = [str(level["label"]).strip() for level in column["levels"]]
    kept = [f for f in program.get("population") or [] if f["variable"] == exposure and f["levels"]]
    for f in kept:
        shown = [label for label in shown if label in {str(x).strip() for x in f["levels"]}]
    count = len(shown) + (1 if column.get("merged") and not kept else 0)
    contrast = ((mapping(ws, "estimands").get(hid) or {}).get("exposure") or {}).get("contrast")
    needed = [
        *([program["reference_level"]] if program.get("reference_level") is not None else []),
        *(contrast if isinstance(contrast, list) else []),
    ]
    dropped = sorted({str(x).strip() for x in needed} - set(shown)) if kept else []
    if dropped:
        return [
            say(
                "exposure_levels_dropped",
                hid=hid,
                exposure=exposure,
                dropped=short_list(dropped, 8),
                kept=short_list(shown, 8),
            )
        ]
    if two and count != 2:
        return [
            say(
                "exposure_levels_two",
                hid=hid,
                family=family,
                exposure=exposure,
                count=count,
                kept=short_list(shown, 8),
            )
        ]
    if many and count < 3:
        return [say("exposure_levels_many", hid=hid, family=family, exposure=exposure, count=count)]
    return []


def label_problems(
    ws: Workspace, hid: str, variable: str, field: str, labels: list[str]
) -> list[str]:
    """``labels`` of ``variable`` that are not released labels, or the call to make first."""
    column = shown_levels(ws, variable)
    if column is None:
        return [
            say("levels_unknown", hid=hid, variable=variable, quoted=repr(variable), field=field)
        ]
    shown = [str(level["label"]).strip() for level in column["levels"]]
    absent = [label for label in labels if str(label).strip() not in shown]
    if not absent:
        return []
    return [
        say(
            "label_absent",
            hid=hid,
            field=field,
            absent=", ".join(repr(a) for a in absent),
            variable=variable,
            levels=short_list(shown, 30),
        )
    ]


def log_release(
    ws: Workspace, job_id: str, args: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any]:
    """Add one answer to the release log and keep the answer for the twin."""
    with ws.exclusive():
        return _log_release(ws, job_id, args, answer)


def _log_release(
    ws: Workspace, job_id: str, args: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any]:
    log = release_log(ws)
    entry = {
        "id": f"release-{len(log) + 1}",
        "job_id": job_id,
        "op": RELATIONS,
        "columns": [c["name"] for c in args["columns"]],
        "related": list(args["related"]),
        "population": list(args["population"]),
        "args": args,
        "answer_sha256": sha256_of(answer),
        "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "args_sha256": sha256_of(args),
    }
    put(ws, "releases", [*log, entry], Actor.code)
    put(ws, "release_answers", {**mapping(ws, "release_answers"), entry["id"]: answer}, Actor.code)
    return entry
