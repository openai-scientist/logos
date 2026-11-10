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
from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace
from logos_tables.checks import DataCheck, compile_dictionary
from logos_tables.recipe import DROP_DUPLICATES, RecipeStep
from logos_tables.split import PART_NAMES, coarsest_unit

from logos_dataset import tables
from logos_dataset.data.fitness import fitness
from logos_dataset.data.split import SplitDecision, decide_split
from logos_dataset.workspace import (
    PRIMARY,
    anomalies_of,
    dictionary_of,
    is_exploring,
    limits_of,
    put,
    put_anomalies,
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
PART_LABELS = {name: code for code, name in PART_NAMES.items()}
_QUALITY_KINDS = {"validity": ("range", "levels"), "consistency": ("not_greater", "unique")}


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


# -- data checks ---------------------------------------------------------------------------------


def all_checks(ws: Workspace) -> list[DataCheck]:
    return [DataCheck.model_validate(c) for c in (ws.get("data_checks") or {}).get("checks", [])]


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
            fresh.append({k: v for k, v in entry.items() if k != "origin"})
    if fresh:
        runs.update(tables.ask_one(ctx, ws, PRIMARY, "checks", checks=fresh)["runs"])
    put(ws, "data_checks", {"checks": entries, "runs": runs}, Actor.code)
    found = [_anomaly(e, runs[e["id"]]) for e in entries if runs.get(e["id"], {}).get("failing")]
    put_anomalies(ws, found, drop_prefix="check:")
    quality = (ws.get("profile") or {}).get(PRIMARY)
    if quality is not None:
        profile = dict(ws.get("profile") or {})
        profile[PRIMARY] = fill_quality(quality, entries, runs)
        put(ws, "profile", profile, Actor.code)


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
                "source": "code",
            }
            for c in found
        ],
        drop_prefix="order:",
    )


def _anomaly(check: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    counts = {k: run[k] for k in ("failing", "below", "above") if run.get(k) is not None}
    return {
        "id": f"check:{check['id']}",
        "kind": ANOMALY_KIND[check["kind"]],
        "columns": list(check["columns"]),
        "counts": counts,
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
    counted = tables.ask_one(ctx, ws, PRIMARY, "complete", recipe_of(ws), groups=[columns])
    if "error" in counted:
        return  # the recipe item reports a step that cannot apply
    n_rows, n_complete = counted["rows"], counted["complete"][0]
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
