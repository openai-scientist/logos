"""Values computed from the tables and stored in the workspace: data checks and their anomalies,
the split and the fitness verdict. Every computation over a table goes through ``tables.ask``,
so it runs where the table is. Tools call these after a change, and the
contract checks compare the stored values with what the workspace now implies."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_contract import TableRecipe
from logos_contract.handoff import Fitness
from logos_contract.handoff_dataset import (
    Claim,
    Finding,
    PairFitness,
    SensitivityRequest,
    Timeline,
)
from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace
from logos_tables.checks import DataCheck, compile_dictionary
from logos_tables.quality import suppress_counts
from logos_tables.recipe import DROP_DUPLICATES, RecipeStep
from logos_tables.split import PART_NAMES, coarsest_unit

from logos_dataset import tables
from logos_dataset.data.fitness import fitness
from logos_dataset.data.pair_fitness import (
    PairFacts,
    covariates_of,
    pair_fitness,
    pairs_of,
    reads_levels,
)
from logos_dataset.data.split import SplitDecision, decide_split
from logos_dataset.screen import skipped_for_pairs
from logos_dataset.workspace import (
    MARKS,
    PRIMARY,
    TIME_TIERS,
    anomalies_of,
    dictionary_of,
    findings_of,
    is_exploring,
    limits_of,
    put,
    put_anomalies,
    put_findings,
    question_columns,
    question_rows,
    sources_of,
)

#: The anomaly kind of each kind of data check.
ANOMALY_KIND = {
    "range": "validity",
    "levels": "validity",
    "not_greater": "consistency",
    "unique": "duplicate_keys",
    "not_missing": "missing",
}
#: The sources whose rule may change a value. A rule only a model states is a reading; a rule marked
#: file describes the values the file holds, so a value that fails it contradicts the mark.
CUT_SOURCES = ("codebook", "researcher", "code")
#: The anomaly kind of a failing check whose rule has none of those sources: a finding, which no
#: recipe step and no plan requirement answers.
PLAUSIBILITY = "plausibility"
#: The anomalies that are a statistical doubt about values, kept and analysed both ways.
SUSPICION_KINDS = ("suspect_code", "extreme_values")
PART_LABELS = {name: code for code, name in PART_NAMES.items()}
#: The workspace object that keeps each check ``replace_check`` replaced, for the recipe alone.
REPLACED_CHECKS = "replaced_checks"
_QUALITY_KINDS = {"validity": ("range", "levels"), "consistency": ("not_greater", "unique")}


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


# -- data checks ---------------------------------------------------------------------------------


def all_checks(ws: Workspace) -> list[DataCheck]:
    """Every check a recipe step may cite: the live ones and those ``replace_check`` replaced."""
    live = (ws.get("data_checks") or {}).get("checks", [])
    return [DataCheck.model_validate(c) for c in [*live, *(ws.get(REPLACED_CHECKS) or [])]]


def proposed_checks(ws: Workspace) -> list[dict[str, Any]]:
    return [c for c in (ws.get("data_checks") or {}).get("checks", []) if c["origin"] == "proposed"]


def _with_origin(check: DataCheck, origin: str) -> dict[str, Any]:
    return {**check.model_dump(mode="json"), "origin": origin}


def run_checks(
    ctx: RunContext, ws: Workspace, proposed: list[dict[str, Any]] | None = None
) -> None:
    """Compile the dictionary, add the proposed checks and run every one that is new or changed
    on the primary table. A failing check is an anomaly; the quality profile follows the runs."""
    keep = proposed_checks(ws) if proposed is None else proposed
    compiled = [_with_origin(c, "dictionary") for c in compile_dictionary(dictionary_of(ws))]
    taken = {c["id"] for c in compiled}
    entries = compiled + [c for c in keep if c["id"] not in taken]
    before = ws.get("data_checks") or {}
    old = {c["id"]: c for c in before.get("checks", [])}
    runs: dict[str, Any] = {}
    fresh = []
    for entry in entries:
        prior = (before.get("runs") or {}).get(entry["id"])
        if prior is not None and old.get(entry["id"]) == entry:
            runs[entry["id"]] = prior
        else:
            fresh.append({k: v for k, v in entry.items() if k not in ("origin", "evidence")})
    if fresh:
        runs.update(tables.ask_one(ctx, ws, PRIMARY, "checks", checks=fresh)["runs"])
    put(ws, "data_checks", {"checks": entries, "runs": runs}, Actor.code)
    min_cell = limits_of(ws).min_cell
    found = [
        _anomaly(e, runs[e["id"]], min_cell)
        for e in entries
        if runs.get(e["id"], {}).get("failing")
    ]
    put_anomalies(ws, found, drop_prefix="check:")
    put_findings(ws, [_rule_finding(a, runs) for a in found if a["kind"] == PLAUSIBILITY])
    quality = (ws.get("profile") or {}).get(PRIMARY)
    if quality is not None:
        profile = dict(ws.get("profile") or {})
        profile[PRIMARY] = fill_quality(quality, entries, runs)
        put(ws, "profile", profile, Actor.code)


def _rule_finding(anomaly: dict[str, Any], runs: dict[str, Any]) -> Finding:
    """The plausibility finding of a failing check whose rule has no source that may cut."""
    check_id = anomaly["id"].removeprefix("check:")
    run = runs[check_id]
    return Finding(
        id=anomaly["id"],
        check_id=check_id,
        category="plausibility",
        columns=anomaly["columns"],
        counts={k: run[k] for k in ("failing", "rows_checked") if run.get(k) is not None},
        text=anomaly["text"],
    )


def _holds_rows(anomaly: dict[str, Any]) -> bool:
    """Whether a statistical doubt about values names rows a later stage can leave out. A column
    that is only lopsided has none (``n_rows`` 0): it stays a finding and asks for no fork. A count
    hidden under the minimum cell (None) still has rows."""
    return (anomaly.get("counts") or {}).get("n_rows", 1) != 0


def sensitivity_requests(ws: Workspace) -> list[SensitivityRequest]:
    """What the later stages must analyse both ways, for the columns of the question map. No test on
    a table can rule out that cells are missing because of their own value, so a column with any
    empty cell always has a request; a statistical doubt about values has one per anomaly that
    names rows to leave out and that no recipe step answered. A cell is empty in the table after
    the recipe: a value the recipe cut counts, and a word the recipe keeps as an answer does not."""
    asked = question_columns(ws)
    answered = {step.cites for step in recipe_steps(ws)}
    counted = ws.get("pair_complete") or {}
    filled = counted.get("columns") or {}
    variables = {v["name"]: v for v in (ws.get("data_card") or {}).get("variables", [])}

    def has_empty(column: str) -> bool:
        if column in filled and counted.get("rows") is not None:
            return filled[column] < counted["rows"]
        # a share rounds one empty cell of many rows away; a column not counted is not complete
        return ((variables.get(column) or {}).get("summary") or {}).get("n_missing", 1) != 0

    requests = [
        SensitivityRequest(
            id=f"mnar:{column}",
            column=column,
            kind="missing_not_at_random",
            reason=f"{column} has empty cells and the table cannot show whether they are empty "
            "because of the value they would hold",
        )
        for column in asked
        if has_empty(column)
    ]
    distance = limits_of(ws).outlier_distance
    requests += [
        SensitivityRequest(
            id=f"suspicion:{anomaly['id']}",
            column=column,
            kind=anomaly["kind"],
            reason=f"{column} holds values that look wrong to a statistical check; they stay in "
            "the table because no codebook or researcher rules them out",
            anomaly_id=anomaly["id"],
            value=str(anomaly["value"]) if anomaly["kind"] == "suspect_code" else None,
            distance=distance if anomaly["kind"] == "extreme_values" else None,
        )
        for anomaly in anomalies_of(ws)
        if anomaly["kind"] in SUSPICION_KINDS
        and _holds_rows(anomaly)
        and anomaly["id"] not in answered
        for column in anomaly["columns"]
        if column in asked
    ]
    return requests


def refresh_order_candidates(ctx: RunContext, ws: Workspace) -> None:
    """Find the pairs of numeric columns that share a unit and are almost always in one order, and
    store each as an anomaly. Call it after a unit, a type or a role changes."""
    groups: dict[str, list[str]] = {}
    for row in dictionary_of(ws):
        unit = str(row.get("unit") or "").strip().lower()
        if unit and row.get("type") == "numeric" and row.get("role") != "key":
            groups.setdefault(unit, []).append(row["column"])
    limits = limits_of(ws)
    found = tables.ask_one(
        ctx,
        ws,
        PRIMARY,
        "order_candidates",
        groups={u: c for u, c in groups.items() if len(c) > 1},
        min_cell=limits.min_cell,
        violation_max=limits.order_violation_max,
        ordinal_max_levels=limits.ordinal_max_levels,
    )["candidates"]
    put_anomalies(
        ws,
        [
            {
                "id": f"order:{c['lo']}+{c['hi']}",
                "kind": "order_candidate",
                "columns": [c["lo"], c["hi"]],
                "counts": {"failing": c["violations"], "rows_checked": c["rows"]},
                "text": f"{c['lo']} is usually lower than {c['hi']}: "
                f"{_held(c['violations'], c['rows'], limits.min_cell)} have {c['lo']} higher. "
                "The usual order may hint which of the two was recorded first; it is a hint for "
                "timing, not a check",
                "source": "code",
            }
            for c in found
        ],
        drop_prefix="order:",
    )


def _held(failing: int, checked: int, min_cell: int) -> str:
    """``failing`` of ``checked`` rows as text; a count between 1 and ``min_cell - 1`` shows as
    "some", as the snapshot shows it."""
    shown = suppress_counts({"failing": failing, "checked": checked}, min_cell)
    counts = ["some" if shown[k] is None else str(shown[k]) for k in ("failing", "checked")]
    return f"{counts[0]} of the {counts[1]} rows checked"


def _number(value: Any) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _check_text(check: dict[str, Any], run: dict[str, Any], min_cell: int) -> str:
    """What the failing check means, from its own rule and counts."""
    cols, params, kind = check["columns"], check.get("params") or {}, check["kind"]
    held = _held(run["failing"], run["rows_checked"], min_cell)
    handled = (
        "a cleaning recipe step or a plan requirement must handle them"
        if check.get("source_mark") in CUT_SOURCES
        else "no codebook or researcher states this rule, so the values stay and this is a finding"
    )
    if kind == "range":
        lo, hi = params.get("min"), params.get("max")
        if lo is not None and hi is not None:
            rule = f"from {_number(lo)} to {_number(hi)}"
        else:
            rule = f"at least {_number(lo)}" if lo is not None else f"at most {_number(hi)}"
        return f"{cols[0]} must lie {rule}, and {held} break that range: {handled}"
    if kind == "levels":
        allowed = params.get("allowed") or []
        rule = f"one of the levels {', '.join(map(str, allowed))}" if allowed else "a known level"
        return f"{cols[0]} must hold {rule}, and {held} hold another value: {handled}"
    if kind == "not_greater":
        return (
            f"{cols[0]} must not exceed {cols[1]}, and {held} break that rule: one of the two may "
            "be wrong in those rows"
        )
    if kind == "unique":
        return (
            f"{' and '.join(cols)} should name one row each, and {held} repeat an earlier row's "
            "value: the same record may be entered twice"
        )
    return f"{cols[0]} must not be missing, and {held} have no value"


def _anomaly(check: dict[str, Any], run: dict[str, Any], min_cell: int) -> dict[str, Any]:
    counts = {k: run[k] for k in ("failing", "below", "above") if run.get(k) is not None}
    return {
        "id": f"check:{check['id']}",
        "kind": ANOMALY_KIND[check["kind"]]
        if check.get("source_mark") in CUT_SOURCES
        else PLAUSIBILITY,
        "columns": list(check["columns"]),
        "counts": counts,
        "text": _check_text(check, run, min_cell),
        "source": "code",
    }


def fill_quality(
    quality: dict[str, Any], checks: list[dict[str, Any]], runs: dict[str, Any]
) -> dict[str, Any]:
    """The validity and consistency of each column from the runs of the checks that name it."""
    columns = {}
    for name, dims in quality["columns"].items():
        dims = dict(dims)
        for dim, kinds in _QUALITY_KINDS.items():
            seen = [
                runs[c["id"]]
                for c in checks
                if c["kind"] in kinds and name in c["columns"] and c["id"] in runs
            ]
            checked = sum(r["rows_checked"] for r in seen)
            if seen and checked:
                bad = sum(r["failing"] for r in seen)
                dims[dim] = {"value": round(1 - bad / checked, 4)}
        columns[name] = dims
    return {**quality, "columns": columns}


# -- the cleaned table ---------------------------------------------------------------------------


def recipe_steps(ws: Workspace) -> list[RecipeStep]:
    return [
        RecipeStep.model_validate(s) for s in (ws.get("cleaning_recipe") or {}).get("steps", [])
    ]


def recipe_of(ws: Workspace) -> TableRecipe:
    """The recipe of the workspace with the checks its steps may cite, for a ``tables.ask`` over
    the cleaned table."""
    return TableRecipe(
        steps=[s.model_dump(mode="json") for s in recipe_steps(ws)],
        checks=[c.model_dump(mode="json") for c in all_checks(ws)],
    )


# -- the split -----------------------------------------------------------------------------------


def split_unit(ws: Workspace) -> str | None:
    """The coarsest column that repeats a unit (the fewest units, the first by name on a tie);
    None when no column repeats. ``decide`` may keep a finer column whole when this one leaves
    too few units in a part."""
    return coarsest_unit(ws.get("repeated_units") or [])


def analysis_unit(ws: Workspace) -> str | None:
    """The column whose units an analysis must respect: the coarsest repeated column, named or
    found, with at least ``split_min_units`` units; None when none has that many. A found column
    with fewer units is a grouping and stays a gap of the data card; a named one with fewer has too
    few clusters for a cluster-robust error. It does not depend on how the split drew its parts."""
    return coarsest_unit(ws.get("repeated_units") or [], limits_of(ws).split_min_units)


def split_inputs(ws: Workspace) -> dict[str, Any]:
    """What the split depends on; a stored split with other inputs is stale."""
    recipe = ws.get("cleaning_recipe") or {}
    return {
        "columns": sorted(question_columns(ws)),
        "exploring": is_exploring(ws),
        "recipe": recipe.get("hash"),
        "unit": split_unit(ws),
        "analysis_unit": analysis_unit(ws),
    }


def decide(ws: Workspace, n_rows: int, n_complete: int) -> SplitDecision:
    limits = limits_of(ws)
    return decide_split(
        n_rows,
        n_complete,
        is_exploring(ws),
        limits.exploration_fraction,
        limits.reserve_fraction,
        limits.split_min_rows,
        limits.split_effect_size,
        limits.split_alpha,
        limits.split_power,
        ws.get("repeated_units") or [],
        limits.split_min_units,
    )


def refresh_split(ctx: RunContext, ws: Workspace) -> None:
    """Decide the split again from the cleaned table and the question map, and store it with the
    digest of its mask. Nothing is stored while the question map names no column."""
    columns = question_columns(ws)
    if not columns:
        return
    rows = question_rows(ws)
    pairs = pairs_of(rows)
    groups = [
        columns,
        *([e, o, *covariates_of(rows, e, o)] for e, o in pairs),
        *([c] for c in columns),
    ]
    variables = {v["name"]: v for v in (ws.get("data_card") or {}).get("variables", [])}
    counted = tables.ask_one(
        ctx,
        ws,
        PRIMARY,
        "complete",
        recipe_of(ws),
        groups=groups,
        per_level=[c for c in columns if reads_levels(variables.get(c))],
        min_cell=limits_of(ws).min_cell,
    )
    if "error" in counted:
        return  # the recipe item reports a step that cannot apply
    n_rows, n_complete = counted["rows"], counted["complete"][0]
    by_pair = counted["complete"][1 : 1 + len(pairs)]
    held = [[e, o, n] for (e, o), n in zip(pairs, by_pair, strict=True)]
    filled = dict(zip(columns, counted["complete"][1 + len(pairs) :], strict=True))
    put(
        ws,
        "pair_complete",
        {
            "rows": n_rows,
            "pairs": held,
            "columns": filled,
            "level_counts": counted.get("per_level", {}),
        },
        Actor.code,
    )
    decision = decide(ws, n_rows, n_complete)
    sha = next(s["sha256"] for s in sources_of(ws) if s["id"] == PRIMARY)
    split = tables.ask_one(
        ctx,
        ws,
        PRIMARY,
        "complete",
        recipe_of(ws),
        groups=[columns],
        split={
            "seed_sha256": sha,
            "fractions": decision.fractions,
            "unit_column": decision.unit_column,
        },
    )
    if "error" in split:
        return  # the unit column is not in the cleaned table
    parts = {name: split["parts"].get(name, 0) for name in PART_LABELS}
    mask = split["mask_digest"]
    put(
        ws,
        "split",
        {
            **decision.model_dump(mode="json"),
            "n_rows": n_rows,
            "n_complete": n_complete,
            "parts": parts,
            "mask_digest": mask,
            "overlap": split.get("overlap"),
            "analysis_unit": analysis_unit(ws),
            "inputs": split_inputs(ws),
        },
        Actor.code,
    )


# -- fitness -------------------------------------------------------------------------------------


def decision_of(split: dict[str, Any]) -> SplitDecision:
    keys = ("kind", "fractions", "sizes", "required_n", "reason", "code", "method", "unit_column")
    return SplitDecision.model_validate({k: split.get(k) for k in keys if k in split})


def verdict(ws: Workspace) -> tuple[Fitness, list[str], list[str]] | None:
    """The code verdict with its reasons and rules; ``None`` until the question map, the split
    and the source attributes exist."""
    split, attributes = ws.get("split"), ws.get("source_attributes")
    rows = [
        {"kind": r["kind"], "coverage": r["coverage"], "column": r.get("column")}
        for r in question_rows(ws)
    ]
    if not rows or split is None or attributes is None:
        return None
    return fitness(
        rows,
        attributes,
        ws.get("plan_requirements") or [],
        decision_of(split),
        repeated_of(ws.get("repeated_units"), dictionary_of(ws)),
        open_anomalies(anomalies_of(ws), dictionary_of(ws)),
        duplicates_dropped(ws),
    )


def _time_claim(row: dict[str, Any]) -> Claim:
    """When one column was fixed, as far as its source goes. Code cannot tell whether a passage
    speaks of time or fits the tier a model chose, so a passage is evidence for the researcher.
    This stage never confirms a tier: the time order is asked of the researcher only after there
    are hypotheses, in a later stage, so every tier here is proposed."""
    axis = row.get("time_axis")
    if axis not in TIME_TIERS:
        # no answer yet is code's report; an unknown names who wrote it
        mark = (row.get("source_marks") or {}).get("time_axis")
        source = "code" if axis is None else (mark if mark in MARKS else "model")
        return Claim(source=source, status="unknown")
    claim = row.get("time_claim") or {"source": "model"}
    return Claim(value=axis, status="proposed", **claim)


def timeline_of(ws: Workspace) -> Timeline | None:
    """The tier claim of every column of the dictionary; None before there is a dictionary."""
    rows = dictionary_of(ws)
    if not rows:
        return None
    return Timeline(tiers=list(TIME_TIERS), columns={r["column"]: _time_claim(r) for r in rows})


def pair_fitness_of(ws: Workspace) -> list[PairFitness]:
    """How far each exposure and outcome pair of the question map can carry a claim."""
    counted = ws.get("pair_complete") or {}
    return pair_fitness(
        PairFacts(
            question_map=[
                {"kind": r["kind"], "coverage": r["coverage"], "column": r.get("column")}
                for r in question_rows(ws)
            ],
            variables={v["name"]: v for v in (ws.get("data_card") or {}).get("variables", [])},
            complete={(e, o): n for e, o, n in counted.get("pairs", [])},
            level_counts=counted.get("level_counts", {}),
            n_rows=counted.get("rows"),
            confirmation_share=((ws.get("split") or {}).get("fractions") or {}).get("confirmation"),
            findings=[Finding.model_validate(f) for f in findings_of(ws)],
            timeline=timeline_of(ws),
            attributes=ws.get("source_attributes") or {},
            repeated=ws.get("repeated_units") or [],
            time_columns=repeated_of(None, dictionary_of(ws))["time_columns"],
            analysis_unit=analysis_unit(ws),
            skipped_checks=skipped_for_pairs(ws),
        ),
        limits_of(ws),
    )


def duplicates_dropped(ws: Workspace) -> int:
    """The rows the recipe drops as exact repeats: the rows of the file less the rows left."""
    if not any(s.kind == DROP_DUPLICATES for s in recipe_steps(ws)):
        return 0
    primary = next((s for s in sources_of(ws) if s["id"] == PRIMARY), None)
    left = (ws.get("cleaning_recipe") or {}).get("rows")
    return max(primary["rows"] - left, 0) if primary and left is not None else 0


def open_anomalies(
    anomalies: list[dict[str, Any]], dictionary: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The anomalies that still limit the verdict: a measure stated by the file or a codebook is
    no longer assumed; a measure the model chose still is."""
    documented = {
        r["column"]
        for r in dictionary
        if (r.get("source_marks") or {}).get("measure") in ("file", "codebook")
    }
    return [
        a
        for a in anomalies
        if a.get("kind") != "measure_assumed" or not set(a.get("columns", [])) <= documented
    ]


def repeated_of(
    units: list[dict[str, Any]] | None, dictionary: list[dict[str, Any]]
) -> dict[str, Any]:
    """Which columns repeat a unit, and which columns carry time: column names and counts only.
    A time axis says whether an exposure could have changed a column, not when it was measured,
    so only a date column carries time."""
    time_columns = [r["column"] for r in dictionary if r.get("type") == "date"]
    return {"units": list(units or []), "time_columns": time_columns}
