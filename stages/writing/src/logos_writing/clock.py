"""The minutes the stage may work on one run.

Past them every check still runs and what it finds is recorded, but no answer goes back to a
model to be repaired and no round is done again: a run ends on the best it has, saying what is
left, and never stops half way.
"""

from __future__ import annotations

import time
from typing import Any

#: When this process first worked on each stage run.
_BEGAN: dict[str, float] = {}


def minutes_worked(ctx: Any) -> float:
    """Minutes the stage has worked on this run, the waits at the researcher's gates left out.
    The clock is this process's: a run taken up again by another process starts it anew, so the
    limit is never met early."""
    key = str(getattr(getattr(ctx, "request", None), "stage_run_id", "") or id(ctx))
    began = _BEGAN.setdefault(key, time.monotonic())
    return (time.monotonic() - began - getattr(ctx, "gate_wait_s", 0.0)) / 60


def out_of_time(ctx: Any) -> bool:
    """The stage has worked past the minutes its settings give it: from here no answer is
    repaired and no round is done again; the checks still run and what they find is kept."""
    limit = getattr(getattr(ctx, "settings", None), "writing_budget_minutes", 0)
    return bool(limit) and minutes_worked(ctx) >= limit
