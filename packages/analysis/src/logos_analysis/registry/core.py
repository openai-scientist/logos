"""The estimator registry: one estimator and one set of diagnostics per analysis family."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
from logos_contract.artifacts import SURVEY_FAMILIES, AnalysisFamily, IndexedExperiment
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
class Design:
    """The sampling design of the rows of an analysis, one entry per row of ``Analysis.frame``.

    ``weight`` holds the design weights, ``cluster`` and ``strata`` hold labels. The cluster key
    is the pair (stratum, cluster): clusters nest inside strata."""

    weight: np.ndarray
    cluster: np.ndarray
    strata: np.ndarray


@dataclass(frozen=True)
class Analysis:
    """One prepared analysis: its spec row and the complete-case frame it runs on.

    ``frame`` holds the row's variables only: numeric columns as float, categorical columns as
    str, no missing cell. ``levels`` gives the data card's level order of each categorical
    column. ``seed`` drives any resampling. ``design`` is the survey design of the card, or None
    for a simple random sample. ``units`` numbers the repeated unit of each row of ``frame`` (0 up
    to the units - 1) and ``unit_column`` names its column; both are None when the analysis names
    no unit or no unit has two rows among the rows used. ``merge_rare_below`` is the rows under
    which a level of a categorical covariate is merged when the fit separates; None when the
    plan registers no such branch. ``dropped_unseen_level`` counts the rows left out only because
    a categorical level they hold was unseen in the card's release and the card lists no merged
    entry to place it in. ``fits`` keeps the model fits made on this analysis, so its
    estimate and its diagnostics fit the model once; a changed copy starts with none."""

    row: IndexedExperiment
    frame: pd.DataFrame
    levels: dict[str, list[str]]
    seed: int
    design: Design | None = None
    units: np.ndarray | None = None
    unit_column: str | None = None
    merge_rare_below: int | None = None
    dropped_unseen_level: int = 0
    fits: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)


Estimator = Callable[[Analysis], Estimate]
Diagnose = Callable[[Analysis], list[DiagnosticResult]]

#: How a family computes its p value, which decides how a one-sided p value is derived from it:
#: ``symmetric``: a two-sided test of a signed effect whose statistic has a symmetric null
#: distribution (t, z, Wald, normal approximation); ``exact``: a two-sided test of a signed effect
#: whose null distribution is not symmetric or is discrete (Fisher, McNemar, Mann-Whitney);
#: ``omnibus``: a test of a non-negative effect, whose statistic cannot be negative.
PKind = Literal["symmetric", "exact", "omnibus"]
P_KINDS: tuple[str, ...] = get_args(PKind)


@dataclass(frozen=True)
class Entry:
    estimate: Estimator
    diagnose: Diagnose
    p_kind: PKind


def _no_diagnostics(analysis: Analysis) -> list[DiagnosticResult]:
    return []


REGISTRY: dict[AnalysisFamily, Entry] = {}
#: The design-based estimator of each family in ``SURVEY_FAMILIES``.
SURVEY_REGISTRY: dict[AnalysisFamily, Estimator] = {}


def family(name: AnalysisFamily, *, p_kind: PKind, diagnose: Diagnose = _no_diagnostics):
    """Register the decorated function as the estimator of ``name``; ``p_kind`` says how its p
    value is computed."""

    def register(estimator: Estimator) -> Estimator:
        REGISTRY[name] = Entry(estimator, diagnose, p_kind)
        return estimator

    return register


def survey_family(name: AnalysisFamily):
    """Register the decorated function as the design-based estimator of ``name``."""

    def register(estimator: Estimator) -> Estimator:
        SURVEY_REGISTRY[name] = estimator
        return estimator

    return register


def _entry(analysis: Analysis, name: AnalysisFamily | None) -> Entry:
    chosen = name or analysis.row.family
    if chosen is None or chosen not in REGISTRY:
        raise NotComputedError("unsupported")
    return REGISTRY[chosen]


def estimate(analysis: Analysis, name: AnalysisFamily | None = None) -> Estimate:
    """The estimate of the row's family, or of ``name`` (a fallback or a variant)."""
    entry = _entry(analysis, name)
    if analysis.design is None:
        return entry.estimate(analysis)
    chosen = name or analysis.row.family
    if chosen not in SURVEY_FAMILIES or chosen not in SURVEY_REGISTRY:
        raise NotComputedError("design_unsupported")
    return SURVEY_REGISTRY[chosen](analysis)


def diagnose(analysis: Analysis, name: AnalysisFamily | None = None) -> list[DiagnosticResult]:
    return _entry(analysis, name).diagnose(analysis)
