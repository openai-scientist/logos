"""The second computation of a main program's estimate.

``logos_recompute`` rebuilds the analysed rows from the raw file the Platform sent and fits the
model its own way; it shares no code with the registry. The first path gave the estimate, this one
checks it on the same confirmation rows, before the result is posted. The comparison values go into
the posted result (the Platform's envelope); the workspace keeps only the receipt, so no estimate
of this path is in it before the unseal.

A result carries ``second_path``: ``status`` is ``equal`` when every compared field matches,
``differs`` when one does not, ``unproven`` when the second path could not run (the family or the
plan is not covered, the file was not sent or is not a CSV, the program ran with a merge the
second path does not apply). ``reason`` says why in plain words and never quotes a cell.

A free-code confirmation (``rewrite.py``) has the same record, compared by ``compare_estimates``
after the unseal and marked ``method = independent_agent_same_model``."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any

from logos_recompute import MATCH, MISMATCH, Recomputation, Unproven

from logos_execution.workspace import (
    DataUnavailable,
    input_path,
    lock_of,
    plan_of,
    snapshot_of,
)

EQUAL, DIFFERS, UNPROVEN = "equal", "differs", "unproven"
_STATUS = {MATCH: EQUAL, MISMATCH: DIFFERS}
_KEPT = 1  # runs whose raw table is held in memory at once
_lock = threading.Lock()
_held: OrderedDict[tuple[str, str], Recomputation | str] = OrderedDict()


def _recomputation(ctx, ws) -> Recomputation:
    """The raw file of the primary source read once per run; ``Unproven`` with the reason when the
    second path cannot start."""
    snapshot = snapshot_of(ws)
    source = next(
        (
            s
            for s in snapshot.sources
            if s.get("id") == snapshot.source_roles.get("primary")
            or (not snapshot.source_roles.get("primary") and s.get("role") == "primary")
        ),
        None,
    )
    if source is None:
        raise Unproven("the snapshot names no primary source")
    key = (ctx.run_id, str(source.get("sha256")))
    with _lock:
        found = _held.get(key)
        if found is not None:
            _held.move_to_end(key)
    if found is None:
        try:
            path, _ = input_path(ctx, ws, str(source.get("id")))
            found = Recomputation(
                path,
                snapshot.model_dump(mode="json"),
                plan_of(ws).model_dump(mode="json"),
                lock_of(ws).model_dump(mode="json"),
            )
        except DataUnavailable as error:
            # a download that failed may succeed for the next main: nothing is kept for it
            raise Unproven(f"the second computation had no file to read: {error}") from None
        except Unproven as error:
            found = str(error)
        except Exception as error:  # noqa: BLE001 - a file the second path cannot read is unproven
            found = f"the second computation could not read the file ({type(error).__name__})"
        with _lock:
            _held[key] = found
            while len(_held) > _KEPT:
                _held.popitem(last=False)
    if isinstance(found, str):
        raise Unproven(found)
    return found


def second_path(ctx, ws, program: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """The ``second_path`` of the result of a main ``program`` (the plan's own, as a dict).

    ``fields`` holds, for each compared field, the value of the first path and of the second."""
    try:
        if result.get("separation_merged"):
            raise Unproven("the program ran with rare levels merged, which the second path lacks")
        if result.get("estimate") is None:
            raise Unproven("the first path gave no estimate to compare")
        recomputation = _recomputation(ctx, ws)
        if failed := recomputation.failed_checks():
            raise Unproven(
                "the file the second path read is not the one the snapshot names: "
                + ", ".join(failed)
            )
        entry = recomputation.program(program, result)
    except Unproven as error:
        return {"status": UNPROVEN, "reason": str(error)}
    status = _STATUS.get(entry["status"], UNPROVEN)
    found: dict[str, Any] = {"status": status}
    if status == UNPROVEN:
        found["reason"] = entry.get("reason") or "the second computation could not be run"
    else:
        found["fields"] = [
            {k: f[k] for k in ("field", "published", "recomputed", "status")}
            for f in entry["fields"]
        ]
        if status == DIFFERS:
            found["reason"] = "the second path differs in " + ", ".join(
                f["field"] for f in entry["fields"] if f["status"] != MATCH
            )
    return found


#: What the second computation of an analysis written in free code is: another agent of the same
#: model rewrote it from the locked specification alone. It is a second code path, not a second
#: line of thought, and the package says so.
AGENT_METHOD = "independent_agent_same_model"
_ESTIMATE_FIELDS = ("value", "ci_low", "ci_high", "ci90_low", "ci90_high")
_FLOOR = 1e-9  # a value near zero cannot be compared by ratio alone


def unproven(reason: str) -> dict[str, Any]:
    """The ``second_path`` of a free-code result whose second computation gave nothing to
    compare."""
    return {"status": UNPROVEN, "reason": reason, "method": AGENT_METHOD}


def _counted(n_used: Any, facts: dict[str, Any] | None) -> str | None:
    """What an estimate's ``n_used`` counts, from the aggregate counts the runner released for the
    same rows: ``units`` or ``rows``. None when the table does not repeat a unit, a count is not
    released, or ``n_used`` is neither."""
    n_units, n_rows = (facts or {}).get("n_units"), (facts or {}).get("n_rows")
    if n_units is None or n_rows is None or n_units == n_rows:
        return None
    return {n_units: "units", n_rows: "rows"}.get(n_used)


def compare_estimates(
    first: dict[str, Any] | None,
    second: dict[str, Any] | None,
    tolerance: float,
    first_facts: dict[str, Any] | None = None,
    second_facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``second_path`` of two sealed estimates of the same analysis, the code of the first
    path and the code the second agent wrote: ``equal`` when the estimate, both intervals and the
    rows used agree (the numbers within the relative ``tolerance``, the rows exactly), ``differs``
    when one does not, ``unproven`` when either has no estimate. Both are on the confirmation rows
    and in the unit and direction of the code contract, so a sign that flips is a difference.
    ``first_facts`` and ``second_facts`` are what the runner released with each estimate (the rows
    and, for a table that repeats a unit, the units); when both name what ``n_used`` counts and
    the two differ (persons against measurements) the ``unit`` field is a mismatch, so the pair
    is not called agreed whatever the coefficient."""
    if first is None or second is None:
        return unproven(
            "the first computation gave no estimate to compare"
            if first is None
            else "the second computation gave no estimate to compare"
        )
    both_p = first.get("p_value") is not None and second.get("p_value") is not None
    fields = []
    for name in (*_ESTIMATE_FIELDS, *(("p_value",) if both_p else ()), "n_used"):
        a, b = first.get(name), second.get(name)
        if name == "n_used":
            ok = a == b
        else:
            ok = (
                a is not None
                and b is not None
                and math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=_FLOOR)
            )
        fields.append(
            {"field": name, "published": a, "recomputed": b, "status": MATCH if ok else MISMATCH}
        )
    counted = (
        _counted(first.get("n_used"), first_facts),
        _counted(second.get("n_used"), second_facts),
    )
    if None not in counted:
        fields.append(
            {
                "field": "unit",
                "unit_basis": "inferred_from_counts",
                "published": counted[0],
                "recomputed": counted[1],
                "status": MATCH if counted[0] == counted[1] else MISMATCH,
            }
        )
    found: dict[str, Any] = {
        "status": EQUAL if all(f["status"] == MATCH for f in fields) else DIFFERS,
        "fields": fields,
        "method": AGENT_METHOD,
    }
    if found["status"] == DIFFERS:
        found["reason"] = "the second computation differs in " + ", ".join(
            f["field"] for f in fields if f["status"] != MATCH
        )
        found["reason"] += (
            "; a difference does not say whether another estimand, another kind of standard "
            "error or simulation noise (a bootstrap or cross-fit without a shared seed) is "
            "behind it"
        )
        if counted[0] != counted[1] and None not in counted:
            found["reason"] += (
                f" (n_used of the first matches the {counted[0]} and of the second the "
                f"{counted[1]}, so they may not "
                "answer for the same unit)"
            )
        value = fields[0]
        if (
            value["published"]
            and value["recomputed"]
            and value["published"] * value["recomputed"] < 0
        ):
            found["reason"] += " (the two estimates have opposite signs)"
    return found
