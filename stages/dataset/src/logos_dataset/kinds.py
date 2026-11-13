"""The kind of a column and the limits code keeps for it.

A model names the kind of each column from a closed list (``KINDS``) when it describes the columns:
the age of a person in years, a percent, a count. It never gives a number. Code keeps the limits of
each kind in this library, each with where it comes from, and checks that the kind fits the data:
the values are of its sort (numbers, text or dates), and at most ``auto_fix_share_max`` of the
values the column holds lie outside its limits. A kind that does not fit is refused and recorded;
when many values lie outside, the column may be in another unit, and code says so in a finding.

When the kind fits and some values lie outside its limits, code adds a data check with those limits
(source mark ``registry``) and a recipe step that sets the values outside to missing. The step can
be undone (``undo``), and it never touches an exposure or an outcome: their values stay, and a
sensitivity request asks the later stages to analyse the column with and without them. The change
is decided by code from the library, never by the model's guess.
"""

from __future__ import annotations

from typing import Any

from logos_contract.handoff_dataset import Finding, SensitivityRequest
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.loop import wait_for_derived
from logos_tables.recipe import RecipeStep

from logos_dataset import derived, screen
from logos_dataset.data.kind_library import BY_NAME, Kind, limits_of_kind
from logos_dataset.data.recipe import REGISTRY
from logos_dataset.workspace import (
    limits_of,
    put,
    put_findings,
    question_columns,
    roles_of,
)

#: The workspace object of the kinds: ``{column: record}``.
KINDS_OBJECT = "column_kinds"
CHECK_PREFIX = "kind:"
MISFIT = "kind_misfit"
_QUESTION_ROLES = ("exposure", "outcome")


def records(ws: Workspace) -> dict[str, dict[str, Any]]:
    return dict(ws.get(KINDS_OBJECT) or {})


def _sort_refusal(ws: Workspace, column: str, kind: Kind) -> str | None:
    """Why the column does not hold values of the kind's sort, or None."""
    from logos_dataset.tools.common import numeric_columns, profiled_type  # the tools read this

    if kind.holds == "number" and column not in numeric_columns(ws):
        return f"{column} does not hold numbers, and {kind.name} is a number"
    if kind.holds == "date" and profiled_type(ws, column) != "date":
        return f"{column} was not read as dates, and {kind.name} is a date"
    if kind.holds == "text" and profiled_type(ws, column) != "string":
        return f"{column} does not hold text, and {kind.name} is text"
    return None


def _entry(column: str, low: float | None, high: float | None, mark: str) -> dict[str, Any]:
    return {
        "id": f"{CHECK_PREFIX}{column}",
        "kind": "range",
        "columns": [column],
        "params": {"min": low, "max": high},
        "source_mark": mark,
        "origin": REGISTRY,
    }


def judge(ctx: Any, ws: Workspace, column: str, name: str) -> dict[str, Any]:
    """The record of the kind ``name`` a model named for ``column``: whether it fits the data and,
    when it has limits, how many values lie outside them."""
    kind = BY_NAME[name]
    record: dict[str, Any] = {"kind": name, "source": "model", "fit": True, "fix": "none"}
    if reason := _sort_refusal(ws, column, kind):
        return {**record, "fit": False, "reason": reason}
    low, high = limits_of_kind(kind)
    if low is None and high is None:
        return record
    run = derived.trial_runs(ctx, ws, [_entry(column, low, high, REGISTRY)])
    run = run.get(f"{CHECK_PREFIX}{column}") or {}
    failing, checked = int(run.get("failing") or 0), int(run.get("rows_checked") or 0)
    record |= {
        "limits": {"min": low, "max": high, "source": kind.source},
        "failing": failing,
        "rows_checked": checked,
    }
    if checked == 0:
        return {**record, "fit": False, "reason": f"{column} holds no value to read"}
    if failing / checked > limits_of(ws).auto_fix_share_max:
        return {
            **record,
            "fit": False,
            "reason": f"more of {column} lies outside the limits of {name} than code may change: "
            "the column may be in another unit or of another kind",
        }
    return {**record, "fix": "applied" if failing else "none"}


def store(ctx: Any, ws: Workspace, named: dict[str, str]) -> None:
    """Judge each kind a model named and keep the records; a kind the researcher or an undo set
    stays as it is. Code then runs the checks again and puts the recipe steps in line."""
    held = records(ws)
    changed = False
    for column, name in named.items():
        if name not in BY_NAME or (held.get(column) or {}).get("fix") == "undone":
            continue
        record = judge(ctx, ws, column, name)
        if held.get(column) != record:
            held[column] = record
            changed = True
    if not changed:
        return
    put(ws, KINDS_OBJECT, held, Actor.code)
    _put_misfits(ws)
    derived.run_checks(ctx, ws)
    settle(ctx, ws)


def entries(ws: Workspace) -> list[dict[str, Any]]:
    """The data checks of the kinds that fit and have limits. An undone change keeps its check as
    a reading (source mark ``model``), so its values stay and its failure is a finding."""
    found = []
    for column, record in records(ws).items():
        limits = record.get("limits")
        if not record.get("fit") or not limits:
            continue
        mark = "model" if record.get("fix") == "undone" else REGISTRY
        found.append(_entry(column, limits["min"], limits["max"], mark))
    return found


def _put_misfits(ws: Workspace) -> None:
    """A finding for each column whose values lie outside the limits of its kind too often for code
    to change them: the column may be in another unit."""
    found = []
    for column, record in records(ws).items():
        if record.get("fit") or "limits" not in record:
            continue
        found.append(
            Finding(
                id=f"{MISFIT}:{column}",
                check_id=MISFIT,
                category="plausibility",
                columns=[column],
                counts={"failing": record["failing"], "rows_checked": record["rows_checked"]},
                text=f"{column} was named {record['kind']}, but {held_text(ws, record)} lie "
                "outside its limits: it may be in another unit or of another kind, so code "
                "changed no value",
            )
        )
    put_findings(ws, found, drop_prefix=f"{MISFIT}:")


def held_text(ws: Workspace, record: dict[str, Any]) -> str:
    return derived._held(record["failing"], record["rows_checked"], limits_of(ws).min_cell)


def _wanted_steps(ws: Workspace) -> list[RecipeStep]:
    """The steps the applied changes call for: never on an exposure or an outcome, and only for a
    check that runs and fails now."""
    roles = roles_of(ws)
    runs = (ws.get("data_checks") or {}).get("runs") or {}
    steps = []
    for column, record in records(ws).items():
        check_id = f"{CHECK_PREFIX}{column}"
        if record.get("fix") != "applied" or roles.get(column) in _QUESTION_ROLES:
            continue
        if not (runs.get(check_id) or {}).get("failing"):
            continue
        steps.append(
            RecipeStep(
                kind="set_invalid_missing",
                column=column,
                cites=f"check:{check_id}",
                check_id=check_id,
            )
        )
    return steps


def settle(ctx: Any, ws: Workspace) -> None:
    """Put the recipe in line with the applied changes: add the step of each, and take out the
    step of a change that was undone or of a column that became an exposure or an outcome. It waits
    for the screening only when the recipe has to change: the steps and the checks they run write
    what a screening writes, and a screening that finds the recipe as it read it is left alone."""
    if ws.get("cleaning_recipe") is None and not any(
        r.get("fix") == "applied" for r in records(ws).values()
    ):
        return
    if _recipe_change(ws) is None:
        return
    wait_for_derived((screen.DERIVED,))
    if (change := _recipe_change(ws)) is not None:  # the wait may have let the recipe move
        derived.store_recipe(ctx, ws, change)


def _recipe_change(ws: Workspace) -> list[RecipeStep] | None:
    """The steps the recipe should hold, or None when it already holds the steps the applied changes
    call for."""
    steps = derived.recipe_steps(ws)
    others = [s for s in steps if not str(s.check_id or "").startswith(CHECK_PREFIX)]
    ours = [s for s in steps if str(s.check_id or "").startswith(CHECK_PREFIX)]
    wanted = _wanted_steps(ws)
    if [s.model_dump() for s in ours] == [s.model_dump() for s in wanted]:
        return None
    return [*others, *wanted]


def undo(ctx: Any, ws: Workspace, column: str) -> None:
    """Undo the change of ``column``: its values come back, and its check stays as a reading."""
    held = records(ws)
    held[column] = {**held[column], "fix": "undone"}
    put(ws, KINDS_OBJECT, held, Actor.code)
    derived.run_checks(ctx, ws)
    settle(ctx, ws)


def undoable(ws: Workspace) -> list[str]:
    """The columns whose change can be undone: code set some of their values to missing. An
    exposure or an outcome keeps its values, so it has nothing to undo, and its sensitivity
    request stays."""
    roles = roles_of(ws)
    return [
        c
        for c, r in records(ws).items()
        if r.get("fix") == "applied" and roles.get(c) not in _QUESTION_ROLES
    ]


def sensitivity(ws: Workspace) -> list[SensitivityRequest]:
    """For an exposure or an outcome whose values lie outside the limits of its kind: the values
    stay, and a later stage analyses the column with them and without them."""
    roles = roles_of(ws)
    asked = set(question_columns(ws))
    runs = (ws.get("data_checks") or {}).get("runs") or {}
    found = []
    for column, record in records(ws).items():
        check_id = f"{CHECK_PREFIX}{column}"
        if (
            record.get("fix") != "applied"
            or column not in asked
            or roles.get(column) not in _QUESTION_ROLES
            or not (runs.get(check_id) or {}).get("failing")
        ):
            continue
        limits = record["limits"]
        found.append(
            SensitivityRequest(
                id=f"kind:{column}",
                column=column,
                kind="unconfirmed_rule",
                reason=f"some values of {column} lie outside the limits of its kind "
                f"({record['kind']}: {limits['source']}); a question variable keeps its values, "
                "so the analysis runs with and without them",
                anomaly_id=f"check:{check_id}",
                rule={"kind": "range", "params": {"min": limits["min"], "max": limits["max"]}},
            )
        )
    return found


def lines(ws: Workspace) -> list[str]:
    """The lines of the data card on what code changed by itself and what it refused."""
    roles = roles_of(ws)
    out = []
    for column, record in records(ws).items():
        limits = record.get("limits") or {}
        bounds = _bounds(limits) if limits else ""
        if record.get("fix") == "applied" and roles.get(column) in _QUESTION_ROLES:
            out.append(
                f"- {column} ({record['kind']}): {held_text(ws, record)} lie outside {bounds}; "
                "it is a question variable, so the values stay and the analysis runs both ways"
            )
        elif record.get("fix") == "applied":
            out.append(
                f"- {column} ({record['kind']}): {held_text(ws, record)} outside {bounds} were set "
                f"to missing ({limits.get('source')}). To undo it, ask for undo_kind_fix on "
                f"{column}"
            )
        elif record.get("fix") == "undone":
            out.append(f"- {column} ({record['kind']}): the change was undone; the values stay")
        elif not record.get("fit"):
            out.append(f"- {column}: the kind {record['kind']} was refused: {record['reason']}")
    return out


def _bounds(limits: dict[str, Any]) -> str:
    low, high = limits.get("min"), limits.get("max")
    if low is not None and high is not None:
        return f"the range {derived._number(low)} to {derived._number(high)}"
    if low is not None:
        return f"the limit of at least {derived._number(low)}"
    return f"the limit of at most {derived._number(high)}"
