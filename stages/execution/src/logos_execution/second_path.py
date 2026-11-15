"""The second computation of a main program's estimate.

``logos_recompute`` rebuilds the analysed rows from the raw file the Platform sent and fits the
model its own way; it shares no code with the registry. The first path gave the estimate, this one
checks it on the same confirmation rows, before the result is posted. The comparison values go into
the posted result (the Platform's envelope); the workspace keeps only the receipt, so no estimate
of this path is in it before the unseal.

A result carries ``second_path``: ``status`` is ``equal`` when every compared field matches,
``differs`` when one does not, ``unproven`` when the second path could not run (the family or the
plan is not covered, the file was not sent or is not a CSV, the program ran with a merge the
second path does not apply). ``reason`` says why in plain words and never quotes a cell."""

from __future__ import annotations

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
