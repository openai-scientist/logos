"""What a grader is: a function of an outcome (and its task) that returns one check."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from logos_eval.suite.outcome import Outcome
from logos_eval.suite.tasks import Task

PASS, FAIL, NA = "pass", "fail", "na"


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


def na(key: str, why: str) -> Check:
    return Check(key, NA, why)
