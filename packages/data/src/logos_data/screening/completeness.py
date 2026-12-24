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
from scipy.stats import chi2, chi2_contingency
from scipy.stats import t as t_dist

from logos_data.row_groups import row_groups
from logos_data.screening.model import (
    DECIMALS,
    NOT_READ,
    Found,
    Gate,
    Hit,
    ScreeningArgs,
    Skip,
    Table,
)
from logos_data.small import is_small

_EM_ITERATIONS = 1000
_EM_TOLERANCE = 1e-8
_MAX_CONDITION = 1e10  # a covariance matrix of standardised columns beyond this is singular
_SAME_DISTANCE = 1e-12  # an overlap exactly at the limit stays linked after the subtraction
_NOT_ESTIMABLE = "not_estimable"  # a covariance matrix is singular or the iterations ran out
_NO_PATTERNS = "no_missing_pattern"
_TOO_FEW_COLUMNS = "too_few_columns"  # fewer than two numeric columns that vary, cells missing
_TOO_MANY_COLUMNS = "too_many_columns"  # columns with missing cells past the limit of the test


def _rounded(value: float) -> float:
    return round(float(value), DECIMALS)


def _masks(table: Table) -> pd.DataFrame:
    """The missing cells of the measured columns and of the outcomes, for the columns with at
    least ``min_cell`` of them."""
    a = table.args
    names = [*table.numeric, *table.categorical, *a.outcomes]
    masks = table.frame[names].isna()
    return masks.loc[:, masks.sum() >= a.min_cell]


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


def _parts(
    missing: np.ndarray, closed: np.ndarray | None, stopped: np.ndarray | None, min_cell: int
) -> dict[str, int | None]:
    """The empty cells of a column as three counts that add up: at the closed levels of its gate,
    on rows that stopped before it, and the rest. All three go when any one is under the minimum
    cell, since the others would give it back by subtraction."""
    at_closed = missing & closed if closed is not None else np.zeros_like(missing)
    left = missing & ~at_closed
    at_stop = left & stopped if stopped is not None else np.zeros_like(missing)
    counts = {
        "n_not_asked": int(at_closed.sum()),
        "n_stopped": int(at_stop.sum()),
        "n_left_blank": int((left & ~at_stop).sum()),
    }
    return dict.fromkeys(counts) if any(is_small(n, min_cell) for n in counts.values()) else counts


def _effect(
    answered: np.ndarray, cells: pd.Series, numeric: bool, min_cell: int, max_levels: int
) -> tuple[float, float] | None:
    """How much a column tells the rows that answered from the rows that did not, on the rows
    filled in it: Cramér's V of the levels against the mask for a category (levels of at least
    ``min_cell`` rows), the absolute point-biserial correlation for a number. Both are on the
    scale of a correlation. Returns the effect and its p-value, or None when it is not defined."""
    keep = cells.notna().to_numpy()
    mask = answered[keep]
    if mask.sum() < min_cell or (~mask).sum() < min_cell:
        return None
    if numeric:
        values = cells.to_numpy(dtype=float)[keep]
        if values.std() == 0:
            return None
        r = float(np.corrcoef(mask.astype(float), values)[0, 1])
        n = len(values)
        t = r * np.sqrt((n - 2) / max(1 - r * r, 1e-12))
        return abs(r), float(2 * t_dist.sf(abs(t), n - 2))
    # the rows of the table are the levels in sorted order, the columns "did not answer" and
    # "answered": both sides hold at least ``min_cell`` rows
    codes, levels = pd.factorize(cells[keep].astype(str).to_numpy(), sort=True)
    if len(levels) > max_levels:
        return None  # free text or an identifier: a level per few rows tells nothing
    table = np.bincount(codes * 2 + mask, minlength=2 * len(levels)).reshape(-1, 2)
    table = table[table.sum(axis=1) >= min_cell]
    if table.shape[0] < 2:
        return None
    statistic, p_value, _, _ = chi2_contingency(table, correction=False)
    return float(np.sqrt(statistic / table.sum())), float(p_value)


def _maximum_likelihood_moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Means and covariances of ``x`` (NaN for a missing cell) by maximum likelihood, or None when
    a covariance is singular or the iterations end first."""
    observed = ~np.isnan(x)
    patterns, index, _ = row_groups(observed)
    width = x.shape[1]
    groups = []
    for j, p in enumerate(patterns):
        if not p.any():
            continue
        members = np.flatnonzero(index == j)
        base = x[members]
        if p.all():
            # nothing to fill: the sums of these rows are the same in every iteration
            fixed = (base.sum(axis=0), base.T @ base + len(members) * np.zeros((width, width)))
            groups.append((p, ~p, members, base, fixed))
        else:
            # the index grids of the blocks of the covariance are the same in every iteration
            blocks = (
                np.ix_(~p, p),
                np.ix_(p, p),
                np.ix_(~p, ~p),
            )
            groups.append((p, ~p, members, base, blocks))
    rows = sum(len(g[2]) for g in groups)
    mu = np.nanmean(x, axis=0)
    sigma = np.diag(np.nanvar(x, axis=0))
    try:
        for _ in range(_EM_ITERATIONS):
            first = np.zeros(width)
            second = np.zeros((width, width))
            for seen, unseen, members, base, held in groups:
                if len(held) == 2:  # nothing to fill: the sums of these rows never change
                    first += held[0]
                    second += held[1]
                    continue
                cross_at, seen_at, unseen_at = held
                filled = base.copy()
                extra = np.zeros((width, width))
                cross = sigma[cross_at]
                slope = np.linalg.solve(sigma[seen_at], cross.T).T
                filled[:, unseen] = mu[unseen] + (filled[:, seen] - mu[seen]) @ slope.T
                extra[unseen_at] = sigma[unseen_at] - slope @ cross.T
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
    estimate = _maximum_likelihood_moments(z)
    if estimate is None:
        return None
    mu, sigma = estimate
    observed = ~np.isnan(z)
    patterns, index, _ = row_groups(observed)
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


def _read(cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The rows filled in a predictor, and its cells on those rows."""
    keep = cells.notna().all(axis=1).to_numpy()
    return keep, cells.to_numpy(dtype=float)[keep]
