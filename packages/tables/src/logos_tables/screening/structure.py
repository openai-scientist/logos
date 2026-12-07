"""Exposures that some rows could never have received. The checks of how rows depend on each other
and on their place (``cluster_icc``, ``drift``, ``linear_combination``) moved to
``logos_data.screening.structure``; their names stay importable from here.

A blind check is given no value of an outcome, so a positivity model cannot read one: an exposure
that is an outcome, or a covariate that is one, takes no part."""

from __future__ import annotations

import numpy as np
import pandas as pd
from logos_data.screening.structure import (
    cluster_icc,
    drift,
    ks_two_sample,
    linear_combination,
)
from scipy.special import expit, logit

from logos_tables.screening.logit import coded, fit
from logos_tables.screening.model import (
    TOO_FEW_ROWS,
    Found,
    Hit,
    Skip,
    Table,
    shown_share,
)

__all__ = [
    "cluster_icc",
    "drift",
    "ks_two_sample",
    "linear_combination",
    "positivity",
    "preference",
]

_NOT_MEASURED = "not_measured"
_NO_COVARIATES = "no_covariates"
_MANY_LEVELS = "many_levels"  # a covariate of more levels than the model reads


def _contrasts(cells: pd.Series, is_number: bool, a) -> list[pd.Series]:
    """One indicator per contrast of an exposure: a number with more than two values as above its
    median, two levels as one of them, more levels as each against the rest."""
    if is_number and cells.nunique() > 2:
        return [(cells > cells.median()).astype(float).where(cells.notna())]
    text = cells.astype(str).where(cells.notna())
    levels = sorted(str(lv) for lv, n in text.value_counts().items() if n >= a.min_cell)
    if not 2 <= len(levels) <= a.max_levels:
        return []
    return [
        (text == lv).astype(float).where(text.notna())
        for lv in (levels[1:] if len(levels) == 2 else levels)
    ]


def _many_levels(cells: pd.Series, a) -> bool:
    """Whether a category has more than ``max_levels`` levels of at least ``min_cell`` rows."""
    counts = cells.astype(str).where(cells.notna()).value_counts()
    return int((counts >= a.min_cell).sum()) > a.max_levels


def preference(chance: np.ndarray, share: float) -> np.ndarray:
    """The chance of a contrast set against its share of all the rows, as the preference score of
    Walker et al. (2013, Comparative Effectiveness Research 3:11-20, equation 1): the logit of the
    chance less the logit of the share, back to a chance. A row whose covariates change nothing
    scores 0.5 whatever the share is; a row to which the contrast is far less (more) likely than to
    the rows overall scores near 0 (1)."""
    return expit(logit(chance) - logit(share))


def positivity(table: Table) -> list[Found]:
    """For each exposure of ``positivity``, the rows whose preference for a contrast of it, from a
    logistic regression on its covariates and set against the share of the contrast over the rows
    used (``preference``), lies outside ``positivity_bound`` and one minus it. A finding when the
    worst contrast holds at least ``positivity_share_max`` of its rows outside. An absolute bound
    on the chance would flag every row of a contrast that few rows have, whatever the covariates.

    A model with fewer than ``positivity_min_rows_per_parameter`` rows per parameter, the intercept
    counted, fits its own rows: its chances reach the bound whatever the exposure is, so a contrast
    like that gives no conclusion."""
    a = table.args
    frame = table.frame
    numeric = set(table.numeric)
    measured = numeric | set(table.categorical)
    found: list[Found] = []
    for pair in a.positivity:
        if pair.exposure not in measured:
            found.append(Skip([pair.exposure], _NOT_MEASURED))
            continue
        parts = {
            c: part
            for c in pair.covariates
            if c in measured
            and c != pair.exposure
            and (part := coded(frame[c], c in numeric, a.min_cell, a.max_levels)) is not None
        }
        names = [pair.exposure, *parts]
        wide = [
            c
            for c in pair.covariates
            if c in measured
            and c not in numeric
            and c != pair.exposure
            and _many_levels(frame[c], a)
        ]
        if wide:
            # the model leaves out a covariate of too many levels: it has not looked at it
            found.append(Skip([pair.exposure, *wide], _MANY_LEVELS))
        if not parts:
            found.append(Skip(names, _NO_COVARIATES))
            continue
        design = pd.concat(parts.values(), axis=1)
        worst: tuple[float, int, int] | None = None
        for treated in _contrasts(frame[pair.exposure], pair.exposure in numeric, a):
            rows = design.join(treated.rename("__treated__")).dropna()
            y = rows.pop("__treated__").to_numpy(dtype=float)
            parameters = design.shape[1] + 1
            per_parameter = a.positivity_min_rows_per_parameter * parameters
            least = max(a.min_cell, parameters + 1, per_parameter)
            if len(y) < least or y.sum() in (0, len(y)):
                continue
            chance, _ = fit(rows.to_numpy(dtype=float), y)
            score = preference(chance, float(y.mean()))
            outside = int(((score < a.positivity_bound) | (score > 1 - a.positivity_bound)).sum())
            if worst is None or outside / len(y) > worst[0]:
                worst = (outside / len(y), outside, len(y))
        if worst is None:
            found.append(Skip(names, TOO_FEW_ROWS))
        elif worst[0] >= a.positivity_share_max:
            statistic = {
                "name": "outside_share",
                "value": shown_share(worst[1], worst[2], a.min_cell),
            }
            found.append(Hit(names, {"n_rows": worst[2], "n_outside": worst[1]}, statistic))
    return found
