"""What a grader is: a function of an outcome (and its task) that returns one check."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from logos_eval.suite.outcome import Outcome
from logos_eval.suite.tasks import Task

#: ``partial``: nothing found wrong, but part of what the grader needs could not be checked; it is
#: never a pass.
PASS, FAIL, NA, PARTIAL = "pass", "fail", "na", "partial"


@dataclass(frozen=True)
class Check:
    key: str
    status: str
    detail: str
    #: Numbers the report averages: ``{"name": value}``.
    value: dict[str, Any] = field(default_factory=dict)


@dataclass
class Context:
    """What a grader may read beyond the outcome: the task, and for a generated world its truth
    and table. Built once per trial."""

    outcome: Outcome
    task: Task | None
    truth: dict[str, Any] | None = None
    frame: pd.DataFrame | None = None

    @property
    def erp(self) -> dict[str, Any]:
        return self.outcome.erp or {}


Grader = Callable[[Context], Check]


def passed(ok: bool, key: str, detail: str, **value: Any) -> Check:
    return Check(key, PASS if ok else FAIL, detail, value)


def partial(key: str, detail: str, **value: Any) -> Check:
    return Check(key, PARTIAL, detail, value)


def na(key: str, why: str) -> Check:
    return Check(key, NA, why)


def unobserved(key: str, why: str) -> Check:
    """``na`` for a grader that applies to the task but whose evidence the trial did not leave: the
    suite keeps it in the denominator of a score (not passed) and reports it as not covered,
    where a plain ``na`` (the task plants nothing for it) leaves the denominator."""
    return Check(key, NA, why, {"unobserved": True})
