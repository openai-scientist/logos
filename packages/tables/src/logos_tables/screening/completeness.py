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

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from logos_contract.disclosure import is_small
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2, chi2_contingency
from scipy.stats import t as t_dist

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
    shown_share,
)

_EM_ITERATIONS = 1000
_EM_TOLERANCE = 1e-8
_MAX_CONDITION = 1e10  # a covariance matrix of standardised columns beyond this is singular
_SAME_DISTANCE = 1e-12  # an overlap exactly at the limit stays linked after the subtraction
_ORDER_SHUFFLES = 20  # column orders that give the count of stopped rows by chance
_ORDER_SPREADS = 3.0  # standard deviations of that count that a real stop must pass
_ORDER_SEED = 20261109  # fixed, so that a table gives the same answer wherever it is read
_NOT_ESTIMABLE = "not_estimable"  # a covariance matrix is singular or the iterations ran out
_NO_PATTERNS = "no_missing_pattern"
_TOO_FEW_COLUMNS = "too_few_columns"  # fewer than two numeric columns that vary, cells missing
_TOO_MANY_COLUMNS = "too_many_columns"  # columns with missing cells past the limit of the test
_TOO_FEW_CORE_COLUMNS = "too_few_core_columns"  # too few columns most rows answer to see a stop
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


@dataclass(frozen=True)
class _Stops:
    """Who stopped before the end of the file. ``core`` are the file positions of the columns read
    for this, ``cut`` the empty columns at the end that make a stop, ``answered`` the matrix of the
    core columns, ``stopped`` the rows, and ``last_position`` the file position of the last core
    column each row answered, -1 for none."""

    core: np.ndarray
    cut: int
    answered: np.ndarray
    stopped: np.ndarray
    last_position: np.ndarray


def _tails(answered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row, how many columns at the end are empty, and the index of the last column it
    answered (-1 for none)."""
    width = answered.shape[1]
    has = answered.any(axis=1)
    last = width - 1 - np.argmax(answered[:, ::-1], axis=1)
    return np.where(has, width - 1 - last, width), np.where(has, last, -1)


def _stops(table: Table) -> _Stops | None:
    """Rows with at least ``break_off_tail_share`` of the core columns empty at the end of the file,
    as the R package dropout detects a dropout: a run of empty cells that reaches the last
    question. A column is core when at least ``break_off_core_fill`` of the rows answered it or a
    gate closes it for them, so a block few people answer does not make everyone look stopped, and
    a closed cell counts as answered, so a person routed past a block has not stopped. None with
    fewer than ``break_off_min_columns`` core columns."""
    a = table.args
    measured = {*table.numeric, *table.categorical, *a.outcomes}
    names = [str(c) for c in table.frame.columns if c in measured]
    if not names or table.frame.empty:
        return None
    answered = table.frame[names].notna().to_numpy()
    for j, name in enumerate(names):
        if name in table.gates:
            answered[:, j] |= table.gates[name].closed
    core = np.flatnonzero(answered.mean(axis=0) >= a.break_off_core_fill)
    if len(core) < a.break_off_min_columns:
        return None
    held = answered[:, core]
    cut = int(np.ceil(a.break_off_tail_share * len(core)))
    tails, last = _tails(held)
    # a core column is named by its place in the file, not among the measured columns
    positions = np.array([table.frame.columns.get_loc(names[j]) for j in core])
    last_position = np.where(last >= 0, positions[last.clip(min=0)], -1)
    return _Stops(positions, cut, held, tails >= cut, last_position)


def break_off(table: Table) -> list[Found]:
    """Rows that stop before the end of the form, when the order of the file carries that signal.

    The order of the columns is only a guess at the order of the questions. Shuffling the columns
    breaks a real stop, and leaves a pattern that the order does not explain: the count of stopped
    rows must beat the mean of ``_ORDER_SHUFFLES`` shuffled orders by ``_ORDER_SPREADS`` standard
    deviations, the baseline ``quality.repeated_rows_above_chance`` uses for repeats. The column
    named is the one most of these rows stop before."""
    a = table.args
    stops = _stops(table)
    rows = len(table.frame)
    if stops is None or rows == 0:
        # too few columns answered by most rows to tell where a form ends: nothing was judged
        return [Skip([], _TOO_FEW_CORE_COLUMNS)]
    stopped = int(stops.stopped.sum())
    if stopped < max(a.min_cell, a.break_off_share_min * rows):
        return []
    rng = np.random.default_rng(_ORDER_SEED)
    width = stops.answered.shape[1]
    chance = [
        int((_tails(stops.answered[:, rng.permutation(width)])[0] >= stops.cut).sum())
        for _ in range(_ORDER_SHUFFLES)
    ]
    if stopped <= float(np.mean(chance)) + _ORDER_SPREADS * float(np.std(chance)):
        return []
    next_answer = _tails(stops.answered[stops.stopped])[1] + 1
    column = str(table.frame.columns[stops.core[int(np.bincount(next_answer).argmax())]])
    statistic = {"name": "stopped_share", "value": _rounded(stopped / rows)}
    return [Hit([column], {"n_stopped": stopped, "n_rows": rows}, statistic)]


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


def blank_kinds(table: Table) -> list[Found]:
    """For each column of the question with empty cells, what those cells are (``_parts``). A row
    has stopped before a column only when the column lies after the last one it answered: an
    empty question earlier in the form was left blank. Only the mask of the column is read."""
    a = table.args
    frame = table.frame
    stops = _stops(table)
    rows = len(frame)
    found: list[Found] = []
    for column in a.question_columns:
        if column not in frame.columns:
            continue
        missing = frame[column].isna().to_numpy()
        if not missing.any():
            continue
        gate = table.gates.get(column)
        stopped = None
        if stops is not None:
            stopped = stops.stopped & (frame.columns.get_loc(column) > stops.last_position)
        parts = _parts(missing, gate.closed if gate else None, stopped, a.min_cell)
        counts = {"n_missing": int(missing.sum()), **parts, "n_rows": rows}
        share = shown_share(int(missing.sum()), rows, a.min_cell)
        statistic = {"name": "missing_share", "value": share}
        found.append(Hit([column], counts, statistic))
    return found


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


def completers(table: Table) -> list[Found]:
    """For each outcome, the columns that tell the rows that have its value from the rows that
    lack it, strongest first. Only the mask of the outcome is read: a value of it is never an
    input. Rows at the closed levels of the outcome's gate are left out of both sides, since they
    were not asked and are no non-answer. A column is reported when its effect (``_effect``)
    reaches ``completers_min_effect`` and its p-value passes ``mcar_alpha`` divided by the
    number of columns compared (Bonferroni)."""
    a = table.args
    frame = table.frame
    measured = [*table.numeric, *table.categorical]
    found: list[Found] = []
    for outcome in a.outcomes:
        if outcome not in frame.columns:
            continue
        gate = table.gates.get(outcome)
        rows = ~gate.closed if gate is not None else np.ones(len(frame), dtype=bool)
        answered = frame[outcome].notna().to_numpy()[rows]
        part = frame[rows]
        if answered.sum() < a.min_cell or (~answered).sum() < a.min_cell:
            continue
        limit = a.mcar_alpha / max(len(measured), 1)
        effects = []
        for column in measured:
            if column == outcome or (gate is not None and column == gate.by):
                continue
            result = _effect(
                answered, part[column], column in table.numeric, a.min_cell, a.max_levels
            )
            if result is not None and result[0] >= a.completers_min_effect and result[1] < limit:
                effects.append((result[0], column))
        effects = sorted(effects, reverse=True)[: a.completers_max_columns]
        counts = {"n_filled": int(answered.sum()), "n_missing": int((~answered).sum())}
        found += [
            Hit([outcome, column], counts, {"name": "completers_effect", "value": _rounded(effect)})
            for effect, column in effects
        ]
    return found


def _em(x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Means and covariances of ``x`` (NaN for a missing cell) by maximum likelihood, or None when
    a covariance is singular or the iterations end first."""
    observed = ~np.isnan(x)
    patterns, index = np.unique(observed, axis=0, return_inverse=True)
    index = index.ravel()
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


def _read(cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The rows filled in a predictor, and its cells on those rows."""
    keep = cells.notna().all(axis=1).to_numpy()
    return keep, cells.to_numpy(dtype=float)[keep]


def _scored_all(
    masks: np.ndarray, keep: np.ndarray, held: np.ndarray
) -> list[tuple[float, int] | None]:
    """The score test of "this predictor does not change the chance of being missing" for every
    column of ``masks`` (rows x masks, True where missing), in one pass over the rows filled in the
    predictor (``keep`` and ``held`` come from ``_read``): ``n r**2`` for a number
    (Cochran-Armitage), Pearson's chi-squared for the indicators of a category. A mask that is
    constant there, or a predictor with an empty level, has no test. ``masks`` may already be
    floats: the masks enter only through products with the predictor, zero on the other rows, so
    the matrix is neither cut to these rows nor centred."""
    y = np.asarray(masks, dtype=float)
    n = int(keep.sum())
    none: list[tuple[float, int] | None] = [None] * masks.shape[1]
    if n == 0:
        return none
    ones = keep.astype(float) @ y
    if held.shape[1] == 1:
        x = held[:, 0]
        if x.std() == 0:
            return none
        xc = np.zeros(len(keep))
        xc[keep] = x - x.mean()
        # the squares of a centred mask add up to ones * (n - ones) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            statistic = n**2 * (xc @ y) ** 2 / ((xc**2).sum() * ones * (n - ones))
        df = 1
    else:
        groups = np.column_stack([1 - held.sum(axis=1), held])
        size = groups.sum(axis=0)
        if (size == 0).any():
            return none
        spread = np.zeros((len(keep), groups.shape[1]))
        spread[keep] = groups
        filled = spread.T @ y
        observed = np.stack([filled, size[:, None] - filled], axis=2)  # groups x masks x 2
        totals = np.stack([ones, n - ones], axis=1)  # masks x 2
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = size[:, None, None] * totals[None] / n
            statistic = ((observed - expected) ** 2 / expected).sum(axis=(0, 2))
        df = groups.shape[1] - 1
    return [(float(statistic[k]), df) if 0 < ones[k] < n else None for k in range(masks.shape[1])]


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
    tests: list[tuple[str, str, tuple[float, int]]] = []
    thin = [str(t) for t in targets.columns if (~targets[t].to_numpy()).sum() < a.min_cell]
    tested = [t for t in targets.columns if str(t) not in thin]
    masks = targets[tested].to_numpy(dtype=float) if tested else np.zeros((len(frame), 0))
    # every mask against one predictor at a time, then listed target by target as they always were
    scored = {name: _scored_all(masks, keep, held) for name, (keep, held) in read.items()}
    for position, target in enumerate(tested):
        for name in read:
            if name != target and (result := scored[name][position]) is not None:
                tests.append((str(target), name, result))
    if not tests:
        # a column with missing cells and nothing to test it against was not modelled
        return (
            [Skip([str(c) for c in targets.columns], _NO_PREDICTORS)]
            if len(targets.columns)
            else []
        )
    p_values = chi2.sf([r[0] for _, _, r in tests], [r[1] for _, _, r in tests]).tolist()
    keep = _benjamini_hochberg(p_values, a.missing_model_alpha)
    chosen: dict[str, list[tuple[float, str]]] = {}
    for (target, name, (score, _)), passed in zip(tests, keep, strict=True):
        if passed:
            chosen.setdefault(target, []).append((score, name))
    found: list[Found] = [Skip(thin, TOO_FEW_ROWS)] if thin else []
    if past := measured[a.max_columns :]:
        found.append(Skip(past, _TOO_MANY_COLUMNS))

    def modelled(item: tuple[str, list[tuple[float, str]]]) -> Found | None:
        """The result of the model of one column; None when it does not reach the AUC."""
        target, ranked = item
        names = [n for _, n in sorted(ranked, reverse=True)][: a.missing_model_max_predictors]
        design = pd.concat([predictors[n] for n in names], axis=1).dropna()
        y = targets[target].loc[design.index].to_numpy(dtype=float)
        if len(y) < max(a.min_cell, design.shape[1] + 2) or y.sum() == 0 or y.sum() == len(y):
            return Skip([target, *names], TOO_FEW_ROWS)
        chance, fitted = fit(design.to_numpy(dtype=float), y)
        value = auc(y, chance)
        if value < a.missing_model_auc:
            return None
        null = log_likelihood(y, np.full(len(y), y.mean()))
        statistic = {
            "name": "missing_auc",
            "value": _rounded(value),
            "df": design.shape[1],
            "p_value": _rounded(float(chi2.sf(max(2 * (fitted - null), 0.0), design.shape[1]))),
        }
        counts = {"n_rows": len(y), "n_missing": int(y.sum())}
        return Hit([target, *names], counts, statistic)

    # a model only reads the columns it is given: with threads they are fitted side by side, and
    # their results are listed in the order of the columns as they are with one
    if a.threads > 1 and len(chosen) > 1:
        with ThreadPoolExecutor(max_workers=min(a.threads, len(chosen))) as pool:
            results = list(pool.map(modelled, chosen.items()))
    else:
        results = [modelled(item) for item in chosen.items()]
    return [*found, *(r for r in results if r is not None)]
