"""The estimator registry: one estimator and one set of diagnostics per analysis family."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from logos_contract.jobs import DiagnosticResult, Estimate, NotComputed

#: The level of the shown confidence interval; the equivalence interval is 1 - 2 * alpha.
CI_LEVEL = 0.95


class NotComputedError(Exception):
    """The analysis cannot give an estimate; ``reason`` says why. ``columns`` holds the names a
    ``missing_variable`` could not find: names the plan asked for, never a value of the file."""

    def __init__(self, reason: NotComputed, columns: tuple[str, ...] = ()) -> None:
        super().__init__(reason)
        self.reason: NotComputed = reason
        self.columns: tuple[str, ...] = columns


@dataclass(frozen=True)
class Analysis:
    """One prepared analysis: its spec row and the complete-case frame it runs on.

    ``frame`` holds the row's variables only: numeric columns as float, categorical columns as
    str, no missing cell. ``levels`` gives the data card's level order of each categorical
    column. ``seed`` drives any resampling. ``fits`` keeps the model fits made on this
    analysis, so its estimate and its diagnostics fit the model once; a changed copy
    starts with none."""

    row: IndexedExperiment
    frame: pd.DataFrame
    levels: dict[str, list[str]]
    seed: int
    fits: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)


Estimator = Callable[[Analysis], Estimate]
Diagnose = Callable[[Analysis], list[DiagnosticResult]]


@dataclass(frozen=True)
class Entry:
    estimate: Estimator
    diagnose: Diagnose


def _no_diagnostics(analysis: Analysis) -> list[DiagnosticResult]:
    return []


REGISTRY: dict[AnalysisFamily, Entry] = {}


def family(name: AnalysisFamily, *, diagnose: Diagnose = _no_diagnostics):
    """Register the decorated function as the estimator of ``name``."""

    def register(estimator: Estimator) -> Estimator:
        REGISTRY[name] = Entry(estimator, diagnose)
        return estimator

    return register


def _entry(analysis: Analysis, name: AnalysisFamily | None) -> Entry:
    chosen = name or analysis.row.family
    if chosen is None or chosen not in REGISTRY:
        raise NotComputedError("unsupported")
    return REGISTRY[chosen]


def estimate(analysis: Analysis, name: AnalysisFamily | None = None) -> Estimate:
    """The estimate of the row's family, or of ``name`` (a fallback or a variant)."""
    return _entry(analysis, name).estimate(analysis)


def diagnose(analysis: Analysis, name: AnalysisFamily | None = None) -> list[DiagnosticResult]:
    return _entry(analysis, name).diagnose(analysis)
