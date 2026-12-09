"""Two recipes on one parent table (two Working Revisions), as four answers: what differs, how much
it changes, why, and who approved. The outcome is never summarised and never compared cell by
cell: the answers only say whether a differing step touches it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from logos_dataset.cards import measured
from logos_dataset.steps import Outcomes, apply_recipe, protected_of

NO_QUESTION_FIGURE = (
    "a figure of the relation with the outcome is read only through the seal gate (eda/outcome), "
    "so a comparison does not compute one"
)


def _content(step: Mapping[str, Any]) -> tuple[str, list[str], Any]:
    return step["kind"], list(step["columns"]), step["params"]


def _described(step: Mapping[str, Any]) -> dict[str, Any]:
    kind, columns, params = _content(step)
    return {"step": step["id"], "kind": kind, "columns": columns, "params": params}


def _differing(a: Sequence[Mapping], b: Sequence[Mapping]) -> dict[str, list]:
    """Steps only in ``b`` (added), only in ``a`` (removed), and those put in place of one with
    the same kind and columns (changed)."""
    ids_a, ids_b = {s["id"] for s in a}, {s["id"] for s in b}
    removed = [s for s in a if s["id"] not in ids_b]
    added = []
    changed = []
    for step in (s for s in b if s["id"] not in ids_a):
        old = next((r for r in removed if _content(r)[:2] == _content(step)[:2]), None)
        if old is None:
            added.append(step)
        else:
            removed.remove(old)
            changed.append((old, step))
    return {"added": added, "removed": removed, "changed": changed}


def compare(
    parent: pd.DataFrame,
    outcome: Outcomes,
    a: Sequence[Mapping[str, Any]],
    b: Sequence[Mapping[str, Any]],
    *,
    min_cell: int,
) -> dict[str, Any]:
    """``a`` and ``b``: the steps of two revisions, each with its id, kind, step_class, columns,
    params, reason, proposed_by, reviewer, review_reason, state and approved_at. ``outcome``: the
    outcome, or every column declared one: none is summarised or compared cell by cell."""
    protected = protected_of(outcome)
    frame_a = apply_recipe(parent, list(a), outcome)
    frame_b = apply_recipe(parent, list(b), outcome)
    diff = _differing(a, b)
    sides = [("a", s) for s in diff["removed"] + [old for old, _ in diff["changed"]]]
    sides += [("b", s) for s in diff["added"] + [new for _, new in diff["changed"]]]
    touched = [c for _, s in sides for c in s["columns"]]
    common = [c for c in frame_a.columns if c in frame_b.columns]
    retyped = {
        str(c): [str(frame_a[c].dtype), str(frame_b[c].dtype)]
        for c in common
        if frame_a[c].dtype != frame_b[c].dtype and c not in protected
    }
    change = measured(frame_a, frame_b, touched, outcome, min_cell)
    changed_columns = [c for c in change["cells_by_column"] if c not in change["distributions"]]
    if changed_columns:
        extra = measured(frame_a, frame_b, changed_columns, outcome, min_cell)
        change["distributions"].update(extra["distributions"])
    distributions = change.pop("distributions")
    return {
        "what": {
            "added": [_described(s) for s in diff["added"]],
            "removed": [_described(s) for s in diff["removed"]],
            "changed": [
                {"from": _described(old), "to": _described(new)} for old, new in diff["changed"]
            ],
            "schema": {
                "columns_added": change["columns_added"],
                "columns_removed": change["columns_removed"],
                "types_changed": retyped,
            },
            "rows": {
                "a": change["rows_before"],
                "b": change["rows_after"],
                "only_in_a": change["rows_dropped"],
                "only_in_b": change["rows_added"],
            },
            "cells_by_column": change["cells_by_column"],
            "outcome_touched": any(o in touched for o in protected),
        },
        "impact": {
            "rows_changed": change["rows_changed"],
            "cells_changed": change["cells_changed"],
            "cells_to_missing": change["cells_to_missing"],
            "columns": distributions,
            "question_figure": None,
            "question_figure_missing": NO_QUESTION_FIGURE,
        },
        "why": [{"side": side, "step": s["id"], "reason": s["reason"]} for side, s in sides],
        "who": [
            {
                "side": side,
                "step": s["id"],
                "state": s["state"],
                "proposed_by": s["proposed_by"],
                "reviewer": s["reviewer"],
                "review_reason": s["review_reason"],
                "approved_at": s.get("approved_at"),
            }
            for side, s in sides
        ],
    }
