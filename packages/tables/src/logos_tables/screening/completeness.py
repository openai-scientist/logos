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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2

from logos_tables.screening.logit import auc, coded, fit, log_likelihood
from logos_tables.screening.model import (
    DECIMALS,
    NOT_READ,
    TOO_FEW_ROWS,
    Found,
    Gate,
    Hit,
    ScreeningArgs,
    Skip,
    Table,
)

_EM_ITERATIONS = 1000
_EM_TOLERANCE = 1e-8
_MAX_CONDITION = 1e10  # a covariance matrix of standardised columns beyond this is singular
_SAME_DISTANCE = 1e-12  # an overlap exactly at the limit stays linked after the subtraction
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
    """Each block of columns that go missing together, as one finding. Two columns are linked when
    their missing rows overlap by at least ``co_missing_jaccard`` (rows missing in both over rows
    missing in either) on at least ``min_cell`` rows. A block is a cluster of complete linkage on
    one minus that overlap (the Python package missingno clusters missing masks with average
    linkage and only draws them): every two columns of a block are linked, so a block of questions
    a respondent skipped is one fact, and a column that overlaps two blocks does not merge them.
    ``n_both`` is the rows missing in every column of the block, ``n_either`` the rows missing in
    at least one, and the statistic the weakest link, which is the overlap of the two columns of a
    pair.

    Both counts of a pair leave as they are: ``n_either`` is the missing count of one column plus
    that of the other less ``n_both``, and the data card already publishes the missing count of
    each column, so hiding it would protect nothing and would make the overlap wrong."""
    a = table.args
    masks = _masks(table)
    if masks.shape[1] < 2:
        return []
    held = masks.to_numpy(dtype=float)
    both = held.T @ held
    alone = np.diag(both)
    overlap = both / (alone[:, None] + alone[None, :] - both)
    linked = (both >= a.min_cell) & (overlap >= a.co_missing_jaccard)
    np.fill_diagonal(linked, False)
    distance = np.where(linked, 1 - overlap, 1.0)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), "complete")
    group_of = fcluster(tree, 1 - a.co_missing_jaccard + _SAME_DISTANCE, "distance")
    names = [str(c) for c in masks.columns]
    found: list[Found] = []
    for group in pd.unique(group_of[linked.any(axis=1)]):
        members = np.flatnonzero(group_of == group)
        if len(members) < 2:
            continue
        cells = held[:, members] > 0
        links = np.ix_(members, members)
        counts = {"n_both": int(cells.all(axis=1).sum()), "n_either": int(cells.any(axis=1).sum())}
        statistic = {"name": "jaccard", "value": _rounded(overlap[links][linked[links]].min())}
        found.append(Hit([names[i] for i in members], counts, statistic))
    return found


def _coded_levels(cells: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Each filled cell as the number of its label, -1 for an empty cell."""
    codes, labels = pd.factorize(cells.astype(str).where(cells.notna()))
    return codes, [str(label) for label in labels]


def _closed_levels(
    filled_at: np.ndarray, sizes: np.ndarray, rows: int, a: ScreeningArgs
) -> list[int] | None:
    """The indices of the levels of a gate over one column, or None when there is no gate.

    The open levels are those with a filled cell, among levels of at least ``min_cell`` rows; a
    level closes when none of its rows is filled and that absence is not chance: the chance of a
    level of its size being empty at the filled share of the open levels stays under
    ``gated_chance_max``."""
    usable = sizes >= a.min_cell
    opened = usable & (filled_at > 0)
    if not opened.any():
        return None
    open_share = filled_at[opened].sum() / sizes[opened].sum()
    if open_share < a.gated_open_min:
        return None
    closed = usable & (filled_at == 0) & ((1 - open_share) ** sizes <= a.gated_chance_max)
    if not closed.any() or sizes[closed].sum() / rows < a.gated_share_min:
        return None
    levels = np.flatnonzero(closed)
    return levels[np.argsort(-sizes[levels], kind="stable")].tolist()


def gates(table: Table) -> dict[str, Gate]:
    """For each column with missing cells, the gate that closes the most rows: the levels of a
    categorical column of ``max_levels`` at most at which it never has a value, by
    ``_closed_levels``. Exactly no filled cell, so that the sentence "no row at these levels has a
    value" is true of the table.

    An outcome is read only through its mask, and never gates: a check is given a blanked outcome,
    which has no levels. A column whose values may not leave never gates: the gate names levels."""
    a = table.args
    frame = table.frame
    targets = _masks(table)
    rows = len(frame)
    if targets.empty or rows == 0:
        return {}
    filled = ~targets.to_numpy()
    names = [str(c) for c in targets.columns]
    held = set(a.no_value_names)
    best: dict[str, Gate] = {}
    for by in table.categorical:
        if by in held:
            continue
        codes, labels = _coded_levels(frame[by])
        if not 2 <= len(labels) <= a.max_levels:
            continue
        sizes = np.bincount(codes[codes >= 0], minlength=len(labels))
        filled_at = np.stack([filled[codes == level].sum(axis=0) for level in range(len(labels))])
        for j, target in enumerate(names):
            if target == by:
                continue
            closed = _closed_levels(filled_at[:, j], sizes, rows, a)
            if closed is None:
                continue
            at_closed = np.isin(codes, closed)
            if target not in best or at_closed.sum() > best[target].closed.sum():
                best[target] = Gate(by, [labels[i] for i in closed], at_closed)
    return best


def gated_missing(table: Table) -> list[Found]:
    """Each column with a gate (``gates``): the levels, how many rows hold them, and how much of
    the column's empty cells they account for. Only the mask of the column is read."""
    rows = len(table.frame)
    found: list[Found] = []
    for target, gate in table.gates.items():
        missing = int(table.frame[target].isna().sum())
        closed = int(gate.closed.sum())
        counts = {"n_missing": missing, "n_closed": closed, "n_rows": rows}
        statistic = {"name": "gated_share", "value": _rounded(closed / missing)}
        found.append(Hit([target, gate.by], counts, statistic, levels=gate.levels))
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
    cell. The test reads numbers only: a text column or an outcome with missing cells is named as
    not read."""
    a = table.args
    frame = table.frame
    usable = [c for c in table.numeric if frame[c].nunique() >= 2]
    usable.sort(key=lambda c: not frame[c].isna().any())  # stable: table order within each side
    names = usable[: a.little_max_columns]
    left = [c for c in usable[a.little_max_columns :] if frame[c].isna().any()]
    untested: list[Found] = [Skip(left, _TOO_MANY_COLUMNS)] if left else []
    if len(names) < 2:
        measured = [*table.numeric, *table.categorical, *a.outcomes]
        missing = [c for c in measured if frame[c].isna().any()]
        return [Skip(missing, _TOO_FEW_COLUMNS)] if missing else [Skip(names, _NO_PATTERNS)]
    if blind := [c for c in [*table.categorical, *a.outcomes] if frame[c].isna().any()]:
        untested.append(Skip(blind, NOT_READ))
    if not frame[names].isna().to_numpy().any():
        return [Skip(names, _NO_PATTERNS), *untested]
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
    return _scored(missing, *_read(cells))


def _read(cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The rows filled in a predictor, and its cells on those rows."""
    keep = cells.notna().all(axis=1).to_numpy()
    return keep, cells.to_numpy(dtype=float)[keep]


def _scored(missing: np.ndarray, keep: np.ndarray, held: np.ndarray) -> tuple[float, int] | None:
    y = missing[keep].astype(float)
    if y.sum() == 0 or y.sum() == len(y):
        return None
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
    ``missing_model_auc``; its p-value is the likelihood ratio test against the intercept alone. A
    mask with fewer than ``min_cell`` filled rows is named as too few rows, and the columns past
    ``max_columns`` as predictors it did not try."""
    a = table.args
    frame = table.frame
    targets = _masks(table)
    numeric = set(table.numeric)
    measured = [*table.numeric, *table.categorical]
    predictors = {
        name: part
        for name in measured[: a.max_columns]
        if (part := coded(frame[name], name in numeric, a.min_cell, a.max_levels)) is not None
    }
    read = {name: _read(part) for name, part in predictors.items()}
    tests: list[tuple[str, str, float, float]] = []
    thin: list[str] = []
    for target in targets.columns:
        missing = targets[target].to_numpy()
        if (~missing).sum() < a.min_cell:
            thin.append(str(target))
            continue
        for name, (keep, held) in read.items():
            if name != target and (result := _scored(missing, keep, held)) is not None:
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
    found: list[Found] = [Skip(thin, TOO_FEW_ROWS)] if thin else []
    if past := measured[a.max_columns :]:
        found.append(Skip(past, _TOO_MANY_COLUMNS))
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
