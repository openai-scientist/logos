"""How the missing cells of a table lie: which sets of columns are missing together, whether the
pattern is compatible with cells missing completely at random, and which columns tell the rows
that are missing from the rows that are not.

An outcome takes part only through the mask of its missing cells, which is all a blind check is
given: its missingness can be explained, and its values never explain anything.

``little_mcar`` follows ``mcar_test`` of the R package naniar (Little 1988, JASA): maximum
likelihood means and covariances of the numeric columns by the EM algorithm, then for each pattern
of missing cells the Mahalanobis distance of the pattern's means from them, weighted by the
pattern's rows, on the sum over patterns of the observed columns minus the number of columns
degrees of freedom. A row with no filled column takes no part."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from logos_tables.screening.logit import auc, coded, fit, log_likelihood
from logos_tables.screening.model import DECIMALS, TOO_FEW_ROWS, Found, Hit, Skip, Table

_EM_ITERATIONS = 1000
_EM_TOLERANCE = 1e-8
_MAX_CONDITION = 1e10  # a covariance matrix of standardised columns beyond this is singular
_NOT_ESTIMABLE = "not_estimable"  # a covariance matrix is singular or the iterations ran out
_NO_PATTERNS = "no_missing_pattern"
_TOO_FEW_COLUMNS = "too_few_columns"  # fewer than two numeric columns that vary, cells missing
_TOO_MANY_COLUMNS = "too_many_columns"  # columns with missing cells past the limit of the test
_NO_PREDICTORS = "no_predictors"  # no column could be tested against a missing mask


def _rounded(value: float) -> float:
    return round(float(value), DECIMALS)


def _masks(table: Table) -> pd.DataFrame:
    """The missing cells of the measured columns and of the outcomes, for the columns with at
    least ``min_cell`` of them."""
    a = table.args
    names = [*table.numeric, *table.categorical, *a.outcomes]
    masks = table.frame[names].isna()
    return masks.loc[:, masks.sum() >= a.min_cell]


def missing_patterns(table: Table) -> list[Found]:
    """Each set of two or more columns missing on the same rows and on no other column of the set,
    holding at least ``missing_pattern_share`` of the rows."""
    a = table.args
    masks = _masks(table)
    rows = len(table.frame)
    if masks.shape[1] < 2 or rows == 0:
        return []
    patterns, sizes = np.unique(masks.to_numpy(), axis=0, return_counts=True)
    found: list[Found] = []
    for pattern, size in zip(patterns, sizes, strict=True):
        if pattern.sum() >= 2 and size >= a.min_cell and size / rows >= a.missing_pattern_share:
            statistic = {"name": "pattern_share", "value": _rounded(size / rows)}
            columns = [str(c) for c, on in zip(masks.columns, pattern, strict=True) if on]
            found.append(Hit(columns, {"n_pattern": int(size), "n_rows": rows}, statistic))
    return found


def co_missing(table: Table) -> list[Found]:
    """Each pair of columns whose missing rows overlap by at least ``co_missing_jaccard``: rows
    missing in both over rows missing in either.

    Both counts leave as they are: ``n_either`` is the missing count of one column plus that of the
    other less ``n_both``, and the data card already publishes the missing count of each column, so
    hiding it would protect nothing and would make the overlap wrong."""
    a = table.args
    masks = _masks(table)
    if masks.shape[1] < 2:
        return []
    held = masks.to_numpy(dtype=float)
    both = held.T @ held
    alone = np.diag(both)
    found: list[Found] = []
    names = [str(c) for c in masks.columns]
    for i, first in enumerate(names):
        for j in range(i + 1, len(names)):
            overlap = int(both[i, j])
            either = int(alone[i] + alone[j] - overlap)
            if overlap >= a.min_cell and overlap / either >= a.co_missing_jaccard:
                statistic = {"name": "jaccard", "value": _rounded(overlap / either)}
                counts = {"n_both": overlap, "n_either": either}
                found.append(Hit([first, names[j]], counts, statistic))
    return found


def _em(x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Means and covariances of ``x`` (NaN for a missing cell) by maximum likelihood, or None when
    a covariance is singular or the iterations end first."""
    observed = ~np.isnan(x)
    patterns, index = np.unique(observed, axis=0, return_inverse=True)
    index = index.ravel()
    groups = [(p, np.flatnonzero(index == j)) for j, p in enumerate(patterns) if p.any()]
    rows = sum(len(g) for _, g in groups)
    mu = np.nanmean(x, axis=0)
    sigma = np.diag(np.nanvar(x, axis=0))
    width = x.shape[1]
    try:
        for _ in range(_EM_ITERATIONS):
            first = np.zeros(width)
            second = np.zeros((width, width))
            for seen, members in groups:
                filled = x[members].copy()
                extra = np.zeros((width, width))
                unseen = ~seen
                if unseen.any():
                    cross = sigma[np.ix_(unseen, seen)]
                    slope = np.linalg.solve(sigma[np.ix_(seen, seen)], cross.T).T
                    filled[:, unseen] = mu[unseen] + (filled[:, seen] - mu[seen]) @ slope.T
                    extra[np.ix_(unseen, unseen)] = sigma[np.ix_(unseen, unseen)] - slope @ cross.T
                first += filled.sum(axis=0)
                second += filled.T @ filled + len(members) * extra
            new_mu = first / rows
            new_sigma = second / rows - np.outer(new_mu, new_mu)
            if np.linalg.cond(new_sigma) > _MAX_CONDITION:
                return None
            change = max(np.abs(new_mu - mu).max(), np.abs(new_sigma - sigma).max())
            mu, sigma = new_mu, new_sigma
            if change < _EM_TOLERANCE:
                return mu, sigma
    except np.linalg.LinAlgError:
        return None
    return None


def little_statistic(x: np.ndarray) -> tuple[float, int, float, int] | None:
    """Little's statistic of ``x``: the statistic, its degrees of freedom, the p-value and the
    number of patterns. None when it is not defined."""
    filled = np.nanstd(x, axis=0)
    z = (x - np.nanmean(x, axis=0)) / filled
    estimate = _em(z)
    if estimate is None:
        return None
    mu, sigma = estimate
    observed = ~np.isnan(z)
    patterns, index = np.unique(observed, axis=0, return_inverse=True)
    index = index.ravel()
    statistic = 0.0
    seen_columns = 0
    try:
        for j, seen in enumerate(patterns):
            if not seen.any():
                continue
            rows = z[index == j][:, seen]
            gap = rows.mean(axis=0) - mu[seen]
            statistic += len(rows) * float(gap @ np.linalg.solve(sigma[np.ix_(seen, seen)], gap))
            seen_columns += int(seen.sum())
    except np.linalg.LinAlgError:
        return None
    df = seen_columns - x.shape[1]
    return (statistic, df, float(chi2.sf(statistic, df)), len(patterns)) if df > 0 else None


def little_mcar(table: Table) -> list[Found]:
    """Little's test over the numeric columns that vary, those with missing cells first and at most
    ``little_max_columns`` of them. A finding when its p-value is below ``mcar_alpha``. The columns
    with missing cells that the limit leaves out are named as untested; with fewer than two usable
    columns the test cannot run, which is no missing pattern only when no measured column misses a
    cell."""
    a = table.args
    frame = table.frame
    usable = [c for c in table.numeric if frame[c].nunique() >= 2]
    usable.sort(key=lambda c: not frame[c].isna().any())  # stable: table order within each side
    names = usable[: a.little_max_columns]
    left = [c for c in usable[a.little_max_columns :] if frame[c].isna().any()]
    untested: list[Found] = [Skip(left, _TOO_MANY_COLUMNS)] if left else []
    if len(names) < 2:
        measured = [*table.numeric, *table.categorical]
        missing = [c for c in measured if frame[c].isna().any()]
        return [Skip(missing, _TOO_FEW_COLUMNS)] if missing else [Skip(names, _NO_PATTERNS)]
    if not frame[names].isna().to_numpy().any():
        return [Skip(names, _NO_PATTERNS)]
    x = frame[names].to_numpy(dtype=float)
    result = little_statistic(x)
    if result is None:
        return [Skip(names, _NOT_ESTIMABLE), *untested]
    statistic, df, p_value, patterns = result
    if p_value >= a.mcar_alpha:
        return untested
    columns = [c for c in names if frame[c].isna().any()]
    stat = {
        "name": "little_d2",
        "value": _rounded(statistic),
        "df": df,
        "p_value": _rounded(p_value),
    }
    return [Hit(columns, {"n_rows": len(frame), "n_patterns": patterns}, stat), *untested]


def _score(missing: np.ndarray, cells: pd.DataFrame) -> tuple[float, int] | None:
    """The score test of "this predictor does not change the chance of being missing" over the rows
    filled in the predictor, among rows with enough of both classes: ``n r**2`` for a number
    (Cochran-Armitage), Pearson's chi-squared for the indicators of a category."""
    keep = cells.notna().all(axis=1).to_numpy()
    y = missing[keep].astype(float)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    held = cells.to_numpy(dtype=float)[keep]
    if held.shape[1] == 1:
        if held[:, 0].std() == 0:
            return None
        return len(y) * float(np.corrcoef(y, held[:, 0])[0, 1]) ** 2, 1
    groups = np.column_stack([1 - held.sum(axis=1), held])
    observed = np.column_stack([groups.T @ y, groups.T @ (1 - y)])
    if (observed.sum(axis=1) == 0).any():
        return None
    expected = observed.sum(axis=1, keepdims=True) * observed.sum(axis=0, keepdims=True) / len(y)
    return float(((observed - expected) ** 2 / expected).sum()), groups.shape[1] - 1


def _benjamini_hochberg(p_values: list[float], alpha: float) -> list[bool]:
    order = np.argsort(p_values)
    ranked = np.asarray(p_values)[order]
    limit = alpha * np.arange(1, len(ranked) + 1) / len(ranked)
    passing = np.flatnonzero(ranked <= limit)
    keep = np.zeros(len(ranked), dtype=bool)
    if passing.size:
        keep[order[: passing.max() + 1]] = True
    return keep.tolist()


def missing_model(table: Table) -> list[Found]:
    """For each column with missing cells, the columns that tell its missing rows from the others.

    Each predictor is screened by a score test over the rows filled in it; the tests of the whole
    table are held to the false discovery rate ``missing_model_alpha`` (Benjamini and Hochberg
    1995). The predictors of one column that pass, the strongest ``missing_model_max_predictors``,
    enter one logistic regression of its missing indicator. A finding when that model's AUC reaches
    ``missing_model_auc``; its p-value is the likelihood ratio test against the intercept alone."""
    a = table.args
    frame = table.frame
    targets = _masks(table)
    numeric = set(table.numeric)
    predictors = {
        name: part
        for name in [*table.numeric, *table.categorical][: a.max_columns]
        if (part := coded(frame[name], name in numeric, a.min_cell, a.max_levels)) is not None
    }
    tests: list[tuple[str, str, float, float]] = []
    for target in targets.columns:
        missing = targets[target].to_numpy()
        if (~missing).sum() < a.min_cell:
            continue
        for name, part in predictors.items():
            if name != target and (result := _score(missing, part)) is not None:
                tests.append((str(target), name, result[0], float(chi2.sf(result[0], result[1]))))
    if not tests:
        # a column with missing cells and nothing to test it against was not modelled
        return (
            [Skip([str(c) for c in targets.columns], _NO_PREDICTORS)]
            if len(targets.columns)
            else []
        )
    keep = _benjamini_hochberg([t[3] for t in tests], a.missing_model_alpha)
    chosen: dict[str, list[tuple[float, str]]] = {}
    for (target, name, score, _), passed in zip(tests, keep, strict=True):
        if passed:
            chosen.setdefault(target, []).append((score, name))
    found: list[Found] = []
    for target, ranked in chosen.items():
        names = [n for _, n in sorted(ranked, reverse=True)][: a.missing_model_max_predictors]
        design = pd.concat([predictors[n] for n in names], axis=1).dropna()
        y = targets[target].loc[design.index].to_numpy(dtype=float)
        if len(y) < max(a.min_cell, design.shape[1] + 2) or y.sum() == 0 or y.sum() == len(y):
            found.append(Skip([target, *names], TOO_FEW_ROWS))
            continue
        chance, fitted = fit(design.to_numpy(dtype=float), y)
        value = auc(y, chance)
        if value < a.missing_model_auc:
            continue
        null = log_likelihood(y, np.full(len(y), y.mean()))
        statistic = {
            "name": "missing_auc",
            "value": _rounded(value),
            "df": design.shape[1],
            "p_value": _rounded(float(chi2.sf(max(2 * (fitted - null), 0.0), design.shape[1]))),
        }
        counts = {"n_rows": len(y), "n_missing": int(y.sum())}
        found.append(Hit([target, *names], counts, statistic))
    return found
