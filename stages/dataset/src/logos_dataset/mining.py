"""Data mining that code computes, so that a pattern rests on a method and not on what an agent
happened to write: groups of rows (clusters), the dimensions the columns share (components),
rules between levels (association) and groups of rows where an outcome differs (subgroups).

Each method answers with the evidence that says whether the pattern is more than noise, measured
against data that has none: clusters against one cloud with the table's own columns and ranks
that go together as they do there, and by their stability under resampling (Hennig 2007);
components against shuffled tables (Horn's parallel analysis), each with its own p value; rules
and subgroups with an exact or a Welch test each and the Benjamini-Hochberg procedure over every one
tested, the count of tests given back so the record can count them. A p value from tables with no
structure is drawn sequentially (``sequential_p``): it stops early on noise and goes on far enough
on a strong pattern for its p value to survive the correction over every test the record counts.
Groups of fewer than ``min_cell`` rows are never reported, and no row is ever shown: only counts,
shares, means and the levels a group holds.

Nothing here chooses whether a method suits a question; the agent does, and the result is a
hypothesis. A method that finds nothing says so, with the evidence: no structure is a result.
"""

from __future__ import annotations

import copy
import hashlib
import os
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats
from scipy.special import gammaln
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from logos_data.fdr import benjamini_hochberg
from logos_dataset.steps import cell_key

Method = Literal["clusters", "components", "rules", "subgroups"]
METHODS: tuple[str, ...] = ("clusters", "components", "rules", "subgroups")


class MiningRefused(ValueError):
    """A method that cannot run on what it was given (too few rows, no usable column)."""


class MiningParams(BaseModel):
    """The settings of the methods. Each is a cost or a resolution, not a verdict: what a result
    means is read from its null comparison and its test, never from these."""

    k_max: int = Field(6, ge=2)  # the most clusters tried
    # rows the agent's own method reads in the sandbox (``harness_code``), drawn with its seed; the
    # methods here read every row, so it is no part of what they give
    sample: int = Field(2000, ge=200)
    # the most tables with no structure a null comparison draws: p >= 1/(nulls+1). Drawing stops
    # once ``exceed`` of them are as extreme as the table (Besag and Clifford 1991): a pattern
    # that is noise costs about ``exceed`` draws, and only a strong one reaches the resolution a
    # family of many tests needs
    nulls: int = Field(199, ge=5)
    exceed: int = Field(10, ge=1)
    # tables for the 95th percentile of parallel analysis: a percentile read from 19 draws sat
    # too low and kept a noise component in 13 of 100 tables; an eigenvalue costs little
    component_nulls: int = Field(199, ge=19)
    resamples: int = Field(20, ge=5)  # bootstrap fits for the stability of each cluster
    levels_max: int = Field(30, ge=2)  # most levels of a column a rule or a subgroup reads
    bins: int = Field(4, ge=2)  # quantile bins of a numeric column for rules and subgroups
    shown: int = Field(20, ge=1)  # most rules or subgroups given back, the strongest first
    loadings: int = Field(5, ge=1)  # most columns named for a cluster or a component


def _round(value: float, digits: int = 4) -> float:
    return float(round(float(value), digits))


def _p(value: float) -> float:
    """A p value as it is written: three digits, never a small one as 0."""
    return float(f"{value:.3g}")


# ---- the table a method reads -------------------------------------------------------------------


def _numeric_design(
    frame: pd.DataFrame, columns: list[str]
) -> tuple[np.ndarray, list[str], pd.Index, dict[str, str], list[list[int]]]:
    """The columns as standardised numbers: a column typed numeric as it is, any other as its
    levels (one column each); rows with an empty cell are left out. The types are the typed
    table's: nothing is guessed here. Last, where the levels of each such column stand."""
    parts: list[pd.DataFrame] = []
    levels: list[list[str]] = []
    for c in columns:
        cells = frame[c]
        if pd.api.types.is_numeric_dtype(cells) and not pd.api.types.is_bool_dtype(cells):
            parts.append(cells.astype(float).rename(c).to_frame())
        else:
            dummies = pd.get_dummies(cells.astype("string"), prefix=c, dtype=float)
            dummies[cells.isna().to_numpy()] = np.nan
            parts.append(dummies)
            levels.append(list(dummies.columns))
    if not parts:
        raise MiningRefused("no column to read")
    design = pd.concat(parts, axis=1).dropna()
    keep = design.columns[design.std(ddof=0) > 0]
    design = design[keep]
    if design.shape[1] < 2:
        raise MiningRefused("fewer than two columns vary on the rows that are complete")
    values = (design - design.mean()) / design.std(ddof=0)
    # a column that repeats another (a marker of one level, beside that level) would count the same
    # thing twice: the first is kept, the repeat named in ``repeats``
    seen: dict[bytes, str] = {}
    repeats: dict[str, str] = {}
    for c in values.columns:
        cells = values[c].round(9).to_numpy()
        key = (cells if cells[0] >= 0 else -cells).tobytes()
        if key in seen:
            repeats[str(c)] = seen[key]
        else:
            seen[key] = str(c)
    values = values.drop(columns=list(repeats))
    held = [[j for j, c in enumerate(values.columns) if c in of] for of in map(set, levels)]
    made = values.to_numpy(dtype=float)
    return made, [str(c) for c in values.columns], design.index, repeats, held


#: the most rows a fit that is repeated many times reads: past this many, a seeded sample
FIT_ROWS = 5000


def _shuffled(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each column shuffled on its own: every column's distribution kept, their dependence gone."""
    return np.column_stack([rng.permutation(x[:, j]) for j in range(x.shape[1])])


# ---- clusters -----------------------------------------------------------------------------------


def _best_k(
    x: np.ndarray,
    k_max: int,
    min_cell: int,
    seed: int,
    starts: int = 4,
    pool: ThreadPoolExecutor | None = None,
    tol: float = 1e-4,
) -> Callable[[], tuple[int, float, np.ndarray]]:
    """The k of the highest silhouette (read on at most ``SILHOUETTE_ROWS`` rows, seeded) among
    the splits whose every group holds ``min_cell`` rows or more. With a ``pool`` each k is fitted
    in it, side by side; the answer is read by calling what is given back."""
    ks = list(range(2, min(k_max, len(x) // max(min_cell, 1)) + 1))

    def fit(k: int) -> np.ndarray:
        # one OpenMP thread, set on the thread that fits: the setting is each thread's own
        with threadpool_limits(1, user_api="openmp"):
            return KMeans(k, n_init=starts, random_state=seed, tol=tol).fit_predict(x)

    fits = [pool.submit(fit, k) for k in ks] if pool is not None else None

    def chosen() -> tuple[int, float, np.ndarray]:
        best = (0, -1.0, np.zeros(len(x), dtype=int))
        sample = min(len(x), SILHOUETTE_ROWS)
        made = (f.result() for f in fits) if fits is not None else map(fit, ks)
        for k, labels in zip(ks, made, strict=True):
            if np.bincount(labels).min() < min_cell:
                continue
            score = silhouette_score(x, labels, sample_size=sample, random_state=seed)
            if score > best[1]:
                best = (k, float(score), labels)
        return best

    return chosen


#: rows the silhouette is read on: its cost grows with the square of the rows
SILHOUETTE_ROWS = 1000


def available_cpus() -> int:
    """The processors this process may run on: those it is bound to, within the share of its
    container (cgroup v2 ``cpu.max``, or the two files of cgroup v1), not those of the host."""
    try:
        cpus = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:
        cpus = os.cpu_count() or 1
    for files in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):
        try:
            given = " ".join(Path("/sys/fs/cgroup", f).read_text(encoding="ascii") for f in files)
            quota, period = given.split()[:2]
            if quota not in ("max", "-1"):
                cpus = min(cpus, max(1, int(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
    return max(1, cpus)


#: k-means fits run side by side, one thread each: a fit on its own gains little past four
#: threads, and many at once read Bank's 30,488 rows 2.5 times faster. The sums of a fit are added
#: in another order, so its numbers move in the 15th digit, no more
FITS = max(1, min(16, available_cpus()))
#: the bytes of the copies of the rows the fits running at once may hold (each fit copies the rows
#: it reads): a table of 200 columns and 50,000 rows has four fits at once, not sixteen
MEMORY = 320e6
#: the null clouds drawn ahead of the one being read
CLOUDS_AHEAD = 2
#: the groups of rows of a table already read, by the hash of its numbers and the settings: the
#: same table read again (before and after the outcome is opened) costs nothing
_GROUPS: dict[str, dict[str, Any]] = {}
_GROUPS_LOCK = threading.Lock()


def _workers(nbytes: int) -> int:
    """How many fits of rows of ``nbytes`` run at once: ``FITS``, fewer when their copies would
    pass ``MEMORY``."""
    return max(1, min(FITS, int(MEMORY // max(nbytes, 1))))


def _side_by_side(work: Callable[[Any], Any], items: list[Any], workers: int) -> list[Any]:
    """``work`` on each item, in order, ``workers`` at a time."""
    if workers == 1 or len(items) < 2:
        return [work(i) for i in items]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(work, items))


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def sequential_p(extreme: Iterable[bool], exceed: int) -> tuple[float, int]:
    """The Monte Carlo p value of a statistic over draws with no structure, read in the order they
    were drawn, and how many were read: stopped at the ``exceed``-th draw as extreme as the
    observed, ``exceed / drawn`` (Besag and Clifford 1991); otherwise ``(1 + k) / (1 + drawn)``."""
    k = drawn = 0
    for hit in extreme:
        drawn += 1
        k += bool(hit)
        if k >= exceed:
            return exceed / drawn, drawn
    return (1 + k) / (1 + drawn), drawn


def clusters(
    frame: pd.DataFrame, columns: list[str], *, seed: int, min_cell: int, p: MiningParams
) -> dict[str, Any]:
    """K-means on the standardised columns, k chosen by the silhouette. The structure is judged
    against one cloud that holds the table's own columns (``_one_cloud``; ``null_p``: the share of
    such clouds whose best silhouette is as high), so a skewed column or a column of two levels
    makes no groups by itself: groups are what several columns share. Each cluster is judged by
    its stability, the mean Jaccard of its best match in bootstrap fits (Hennig 2007 reads under 0.6
    as not a real group, over 0.75 as stable). ``profile``: per cluster, each column's mean in
    standard deviations from the whole (a categorical level as its share).
    The groups are fitted on every complete row; the clouds and the bootstrap fits, dozens of
    them, hold at most ``FIT_ROWS`` rows each."""
    x, names, index, repeats, levels = _numeric_design(frame, columns)
    if len(x) < 4 * min_cell:
        raise MiningRefused(f"{len(x)} complete rows: too few to look for groups")
    settings = p.model_dump(exclude={"sample"})
    key = hashlib.sha256(x.tobytes() + repr((x.shape, names, repeats, levels, seed,
                                             min_cell, settings)).encode()).hexdigest()  # fmt: skip
    with _GROUPS_LOCK:
        kept = _GROUPS.get(key)
        if kept is not None:
            return copy.deepcopy(kept)
    made = _clusters(x, names, index, repeats, levels, seed=seed, min_cell=min_cell, p=p)
    with _GROUPS_LOCK:
        while len(_GROUPS) >= 4:
            _GROUPS.pop(next(iter(_GROUPS)))
        _GROUPS[key] = copy.deepcopy(made)
    return made


def _one_cloud(x: np.ndarray, levels: list[list[int]]) -> Callable[..., np.ndarray]:
    """Draws tables with no groups of rows: one Gaussian cloud whose ranks go together as those of
    ``x`` do, each column then given back the values it holds in ``x`` (a Gaussian copula). A plain
    Gaussian cloud (SigClust, Liu et al. 2008) would call any skewed, bounded or two-level column a
    structure. ``levels``: the columns that are the levels of one, of which a row holds one."""
    n, p = x.shape
    scores = stats.norm.ppf((stats.rankdata(x, axis=0) - 0.5) / n)
    spread, axes = np.linalg.eigh(np.corrcoef(scores, rowvar=False))
    root = axes * np.sqrt(np.clip(spread, 0, None))
    ordered = np.sort(x, axis=0)
    numbers = np.setdiff1d(np.arange(p), [j for of in levels for j in of])

    def draw(rng: np.random.Generator, rows: int) -> np.ndarray:
        cloud = rng.standard_normal((rows, p)) @ root.T
        out = np.tile(ordered[0], (rows, 1))
        place = np.argsort(np.argsort(cloud[:, numbers], axis=0), axis=0)
        at = ((place + 0.5) * n / rows).astype(np.int64)
        out[:, numbers] = np.take_along_axis(ordered[:, numbers], at, axis=0)
        for of in levels:
            free = np.arange(rows)
            for j in of:  # each level in turn takes the rows highest in it, as many as hold it
                many = round(int((x[:, j] == ordered[-1, j]).sum()) * rows / n)
                free = free[np.argsort(-cloud[free, j], kind="stable")]
                out[free[:many], j] = ordered[-1, j]
                free = free[many:]
        return out

    return draw


def _turned(x: np.ndarray) -> tuple[np.ndarray, float]:
    """The rows on the principal axes of their covariance, without the axes along which nothing
    varies (a set of levels sums to one); k-means and the silhouette read only distances, which a
    rotation keeps. Also the tolerance of k-means that stops it where it stops on ``x``: sklearn's
    is relative to the mean variance of a column, and the axes left out held none of it."""
    _, spread, axes = np.linalg.svd(np.cov(x, rowvar=False))
    keep = spread > spread.max() * 1e-10
    return x @ axes[keep].T, 1e-4 * int(keep.sum()) / x.shape[1]


def _clusters(
    x: np.ndarray,
    names: list[str],
    index: pd.Index,
    repeats: dict[str, str],
    levels: list[list[int]],
    *,
    seed: int,
    min_cell: int,
    p: MiningParams,
) -> dict[str, Any]:
    again_on = min(len(x), FIT_ROWS)
    rng = np.random.default_rng(seed)
    seen, tol = _turned(x)
    draw = _one_cloud(x, levels)
    workers = _workers(seen.nbytes)
    with ThreadPoolExecutor(workers) as pool:
        k, score, labels = _best_k(seen, p.k_max, min_cell, seed, pool=pool, tol=tol)()
        if k == 0:
            raise MiningRefused(f"no split into groups of at least {min_cell} rows")
        # the null is fitted exactly as the table is: fewer starts would lower its silhouettes and
        # call noise a structure; fewer rows do not lower them, they fit noise a little better
        null: list[float] = []
        # the clouds are drawn in turn, as before, a few fitted at once; the draws past the last
        # one read are given back to ``rng``, which goes on as if they were never made
        hits, ahead, window = 0, [], CLOUDS_AHEAD
        while len(null) < p.nulls and hits < p.exceed:
            while len(null) + len(ahead) < p.nulls and len(ahead) < window:
                cloud, stop = _turned(draw(rng, again_on))
                ahead.append((_best_k(cloud, p.k_max, min_cell, seed, pool=pool, tol=stop),
                              rng.bit_generator.state))  # fmt: skip
            chosen, after = ahead.pop(0)
            null.append(chosen()[1])
            hits += null[-1] >= score
        if ahead:
            pool.shutdown(cancel_futures=True)
            rng.bit_generator.state = after
    null_p, _ = sequential_p((v >= score for v in null), p.exceed)
    stability = np.zeros(k)
    start = np.vstack([seen[labels == c].mean(axis=0) for c in range(k)])
    draws = [rng.choice(len(x), again_on, replace=True) for _ in range(p.resamples)]

    def again(drawn: np.ndarray) -> np.ndarray:
        with threadpool_limits(1, user_api="openmp"):
            return KMeans(k, init=start, n_init=1, random_state=seed, tol=tol).fit_predict(
                seen[drawn]
            )

    # a bootstrap fit holds its draw of the rows and the copy k-means makes of it
    fitted = _side_by_side(again, draws, _workers(2 * seen.nbytes))
    for drawn, labelled in zip(draws, fitted, strict=True):
        for c in range(k):
            mine = labels[drawn] == c
            stability[c] += max(_jaccard(mine, labelled == d) for d in range(k))
    stability /= p.resamples
    groups = []
    for c in range(k):
        rows = labels == c
        centre = x[rows].mean(axis=0)
        order = np.argsort(-np.abs(centre))[: p.loadings]
        groups.append(
            {
                "cluster": c + 1,
                "rows": int(rows.sum()),
                "stability": _round(stability[c], 3),
                "stable": bool(stability[c] >= 0.75),
                "profile": {names[j]: _round(centre[j], 2) for j in order},
            }
        )
    return {
        "method": "clusters",
        "algorithm": "k-means on standardised columns; k by silhouette",
        "rows_used": int(len(x)),
        "rows_complete": int(len(index)),
        "silhouette_sample": {
            "rows": int(min(len(x), SILHOUETTE_ROWS)),
            "of_rows": int(len(x)),
            "seed": seed,
            "why": "the silhouette compares every pair of rows: its memory grows with the square "
            "of the rows, so it is read on rows drawn at random; k-means itself reads them all",
        },
        "check_sample": {"rows": again_on, "of_rows": int(len(x)), "seed": seed},
        "repeated_columns_left_out": repeats,
        "k": k,
        "silhouette": _round(score, 3),
        "null_silhouette_max": _round(max(null), 3),
        "nulls_drawn": len(null),
        "null_p": _round(null_p, 4),
        "structure": bool(null_p <= 0.05),
        "clusters": groups,
        "p_value": [_round(null_p, 6)],
    }


# ---- components ---------------------------------------------------------------------------------


def components(
    frame: pd.DataFrame, columns: list[str], *, seed: int, min_cell: int, p: MiningParams
) -> dict[str, Any]:
    """Principal components of the standardised columns. ``retained``: the components whose
    eigenvalue exceeds the 95th percentile of the same component in shuffled tables (Horn's
    parallel analysis); none means the columns share no dimension beyond chance. Each retained
    component with its share of the variance and its strongest loadings. A component is a
    direction of the data, not a thing to be named."""
    x, names, _, repeats, _ = _numeric_design(frame, columns)
    if len(x) < 4 * min_cell:
        raise MiningRefused(f"{len(x)} complete rows: too few for components")
    rng = np.random.default_rng(seed)
    values, vectors = np.linalg.eigh(np.corrcoef(x, rowvar=False))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    null = np.array(
        [np.sort(np.linalg.eigvalsh(np.corrcoef(_shuffled(x, rng), rowvar=False)))[::-1]
         for _ in range(p.component_nulls)]
    )  # fmt: skip
    bar = np.percentile(null, 95, axis=0)
    # each component's own p value: the share of shuffled tables whose component of the same rank
    # is as large, counting the table (a fixed number of draws: the bar needs them all anyway)
    p_values = (1 + (null >= values).sum(axis=0)) / (1 + len(null))
    retained = 0
    while retained < len(values) and values[retained] > bar[retained]:
        retained += 1
    share = values / values.sum()
    kept = []
    for i in range(retained):
        top = np.argsort(-np.abs(vectors[:, i]))[: p.loadings]
        kept.append(
            {
                "component": i + 1,
                "variance_share": _round(share[i], 3),
                "eigenvalue": _round(values[i], 3),
                "null_95": _round(bar[i], 3),
                "null_p": _round(p_values[i], 4),
                "loadings": {names[j]: _round(vectors[j, i], 2) for j in top},
            }
        )
    return {
        "method": "components",
        "algorithm": "PCA of the correlation matrix; Horn's parallel analysis",
        "rows_used": int(len(x)),
        "columns_used": len(names),
        "repeated_columns_left_out": repeats,
        "retained": retained,
        "components": kept,
        "variance_share_retained": _round(share[:retained].sum(), 3) if retained else 0.0,
        # every component tested, retained or not, so the record counts them all
        "p_value": [_round(v, 6) for v in p_values],
    }


# ---- items: the levels rules and subgroups read --------------------------------------------------


def _items(frame: pd.DataFrame, columns: list[str], min_cell: int, p: MiningParams):
    """Each column as conditions on rows: a categorical column by its levels, a numeric one by
    its quantile bins; a level held by fewer than ``min_cell`` rows is no condition."""
    out: list[tuple[str, str, np.ndarray]] = []
    for c in columns:
        cells = frame[c]
        many = cells.nunique() > p.levels_max
        codes = None
        if pd.api.types.is_numeric_dtype(cells) and not pd.api.types.is_bool_dtype(cells) and many:
            binned = pd.qcut(cells.astype(float), p.bins, duplicates="drop")
            # each bin written once, not each cell: the same text, and its rows by their code
            named = binned.cat.rename_categories(str)
            levels, codes = named.astype("string"), named.cat.codes.to_numpy()
            where = {str(b): i for i, b in enumerate(named.cat.categories)}
        else:
            levels = cells.astype("string")
        counts = levels.value_counts()
        if len(counts) > p.levels_max:
            counts = counts.iloc[: p.levels_max]
        for level, n in counts.items():
            if n >= min_cell:
                rows = (levels == level).fillna(False).to_numpy() if codes is None else (
                    codes == where[str(level)])  # fmt: skip
                out.append((c, str(level), rows))
    return out


def _bootstrap(
    effect, n: int, resamples: int, rng: np.random.Generator
) -> tuple[float, list[float]]:
    """``effect(rows)`` on ``resamples`` bootstrap draws of the ``n`` rows: the share of draws whose
    effect keeps the sign of the effect on every row, and its 2.5% and 97.5% percentiles.
    Stability tells whether a pattern holds on other draws of the same rows; it does not replace
    its test, and a test does not replace it."""
    whole = effect(np.arange(n))
    drawn = np.array([effect(rng.integers(0, n, n)) for _ in range(resamples)], dtype=float)
    return _held(drawn, whole)


def _held(drawn: np.ndarray, whole: float) -> tuple[float, list[float]]:
    """The share of draws with the sign of ``whole``, and their 2.5% and 97.5% percentiles."""
    drawn = drawn[np.isfinite(drawn)]
    if not len(drawn):
        return 0.0, []
    kept = float(np.mean(np.sign(drawn) == np.sign(whole)))
    return _round(kept, 3), [_round(np.percentile(drawn, 2.5)), _round(np.percentile(drawn, 97.5))]


def rules(
    frame: pd.DataFrame, columns: list[str], *, seed: int, min_cell: int, q: float, p: MiningParams
) -> dict[str, Any]:
    """Rules ``A -> B`` between conditions of two different columns: support, confidence and
    lift, each with the one-sided Fisher exact test that B is more frequent where A holds, and
    the Benjamini-Hochberg procedure at ``q`` over every pair of conditions, those that meet on too
    few rows to be shown among them: how often a pair meets is what the test reads, so leaving
    some out by it would let chance through. The test is the same both ways, so a pair is one test.
    A rule of two levels of one column is not tested. Each rule shown carries its bootstrap
    ``stability`` (the share of draws where its lift stays above 1) and the interval of its log
    lift."""
    items = _items(frame, columns, min_cell, p)
    n = len(frame)
    masks = np.array([m for _, _, m in items], dtype=np.float32).reshape(len(items), n)
    together = np.rint(masks @ masks.T).astype(np.int64)  # the rows where both hold
    names = np.array([c for c, _, _ in items], dtype=object)
    a, b = np.nonzero(np.triu(names[:, None] != names[None, :]))
    both, na, nb = together[a, b], together[a, a], together[b, b]
    p_values = _upper_tail(both, na, nb, n)
    adjusted = np.array(benjamini_hochberg(p_values.tolist()))
    tests, recorded = len(a), [_p(v) for v in p_values]
    # each pair is read both ways
    a, b, na, nb = np.r_[a, b], np.r_[b, a], np.r_[na, nb], np.r_[nb, na]
    both, p_values, adjusted = (np.r_[v, v] for v in (both, p_values, adjusted))
    lift = np.round((both / na) / (nb / n), 3)
    kept = np.flatnonzero((adjusted <= q) & (lift > 1) & (both >= min_cell))
    kept = kept[np.lexsort((adjusted[kept], -lift[kept]))]
    rng = np.random.default_rng(seed)
    found = []
    for k in kept[: p.shown]:
        (ca, la, _), (cb, lb, _) = items[a[k]], items[b[k]]
        x, y, z = int(both[k]), int(na[k]), int(nb[k])
        # drawing the rows again draws the four cells of the rule's table from a multinomial
        cells = np.array([x, y - x, z - x, n - y - z + x])
        drawn = rng.multinomial(n, cells / n, p.resamples).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            lifts = np.log(
                drawn[:, 0] * n / ((drawn[:, 0] + drawn[:, 1]) * (drawn[:, 0] + drawn[:, 2]))
            )
        stability, interval = _held(lifts, 1.0)
        found.append(
            {
                "if": {ca: la},
                "then": {cb: lb},
                "rows": x,
                "support": _round(x / n),
                "confidence": _round(x / y),
                "lift": float(lift[k]),
                "p_value": _p(p_values[k]),
                "p_adjusted": _p(adjusted[k]),
                "stability": stability,
                "log_lift_interval": interval,
            }
        )
    return {
        "method": "rules",
        "algorithm": "pairwise rules; one-sided Fisher exact test; Benjamini-Hochberg",
        "rows_used": n,
        "conditions": len(items),
        "tests": tests,
        "found": len(kept),
        "rules": found,
        "p_value": recorded,
    }


def _upper_tail(both: np.ndarray, na: np.ndarray, nb: np.ndarray, n: int) -> np.ndarray:
    """The one-sided Fisher exact test of many 2x2 tables of ``n`` rows at once: the chance of
    ``both`` or more rows in common by the hypergeometric law, summed term by term from the
    nearer end (``scipy.stats`` takes minutes for what a wide table holds)."""
    if not len(both):
        return np.zeros(0)
    na, nb, k = na.astype(float), nb.astype(float), both.astype(float)

    def log_term(k: np.ndarray) -> np.ndarray:
        def choose(m, r):
            return gammaln(m + 1) - gammaln(r + 1) - gammaln(m - r + 1)

        return choose(na, k) + choose(n - na, nb - k) - choose(np.full_like(na, n), nb)

    # above the middle the terms fall going up; below it the rest of the law is summed going down
    up = k > na * nb / n
    at = np.where(up, k, k - 1)
    possible = at >= np.maximum(0, na + nb - n)
    term = np.where(possible, np.exp(log_term(np.where(possible, at, k))), 0.0)
    total = term.copy()
    while np.any(term > total * 1e-12):
        with np.errstate(divide="ignore", invalid="ignore"):
            rise = (na - at) * (nb - at) / ((at + 1) * (n - na - nb + at + 1))
            fall = at * (n - na - nb + at) / ((na - at + 1) * (nb - at + 1))
        term = term * np.where(up, rise, fall)
        total += term
        at = np.where(up, at + 1, at - 1)
    return np.clip(np.where(up, total, 1 - total), 0.0, 1.0)


def _welch(sizes: np.ndarray, sums: np.ndarray, squares: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Welch's two-sided t test of each group against the rest, as ``stats.ttest_ind(...,
    equal_var=False)`` gives it one at a time. ``sums`` and ``squares`` as ``Groups.sums`` reads
    them."""
    n, centre = len(y), float(y.mean())
    all_shift, all_square = float((y - centre).sum()), float(((y - centre) ** 2).sum())
    rest = n - sizes
    shift_in, shift_out = sums - centre * sizes, all_shift - (sums - centre * sizes)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_in = (squares - shift_in**2 / sizes) / (sizes - 1)
        var_out = (all_square - squares - shift_out**2 / rest) / (rest - 1)
        a, b = var_in / sizes, var_out / rest
        t = (shift_in / sizes - shift_out / rest) / np.sqrt(a + b)
        df = (a + b) ** 2 / (a**2 / (sizes - 1) + b**2 / (rest - 1))
        return 2 * stats.t.sf(np.abs(t), df)


def _fisher_two_sided(k: np.ndarray, sizes: np.ndarray, cases: int, n: int) -> np.ndarray:
    """The two-sided Fisher exact test of each table [[k, size - k], [cases - k, ...]] of ``n``
    rows, as ``stats.fisher_exact`` gives it one at a time and by the same rule: the sum of the
    hypergeometric probabilities no larger than that of the table, read as the tail beyond the
    table and the tail beyond the first value on the other side of the mode that is no more
    likely (found by bisection, as ``scipy`` does). The probabilities are read in logs from a
    table of log factorials, so two of them within one part in 10^7 count as equal (as R's
    ``fisher.test`` reads them; ``scipy`` uses 10^-14, finer than logs of numbers this large can
    tell apart)."""
    out = np.ones(len(k))
    if not len(k) or cases in (0, n):
        return out
    k, sizes = np.asarray(k, dtype=np.int64), np.asarray(sizes, dtype=np.int64)
    if cases > n - cases:  # the same tables read from the other class: the same p
        k, cases = sizes - k, n - cases
    lf = gammaln(np.arange(n + 1, dtype=float) + 1)
    whole = lf[n] - lf[cases] - lf[n - cases]
    lo, hi = np.maximum(0, cases - (n - sizes)), np.minimum(sizes, cases)

    def log_p(x: np.ndarray, s: np.ndarray) -> np.ndarray:
        return (lf[s] - lf[x] - lf[s - x] + lf[n - s] - lf[cases - x]
                - lf[n - s - cases + x] - whole)  # fmt: skip

    bar = log_p(k, sizes) + np.log1p(1e-7)
    mode = np.clip((cases + 1) * (sizes + 1) // (n + 2), lo, hi)
    open_ = log_p(mode, sizes) > bar  # else the table is as likely as the mode: p is 1
    below = k < mode
    # the other side: the first value past the mode no more likely than the table
    a = np.where(below, mode, lo - 1)
    b = np.where(below, hi + 1, mode)
    while np.any(open_ & (a < b)):
        mid = np.where(below, (a + b) // 2, (a + b + 1) // 2)
        inside = (mid >= lo) & (mid <= hi)
        low = np.where(inside, log_p(np.clip(mid, lo, hi), sizes) <= bar, True)
        a = np.where(below & ~low, mid + 1, a)
        b = np.where(below & low, mid, b)
        a = np.where(~below & low, mid, a)
        b = np.where(~below & ~low, mid - 1, b)
    other = np.where(below, a, b)
    rows = np.flatnonzero(open_)
    total = _tail(log_p, k[rows], np.where(below[rows], -1, 1), sizes[rows], lo[rows], hi[rows])
    total += _tail(log_p, other[rows], np.where(below[rows], 1, -1), sizes[rows], lo[rows],
                   hi[rows])  # fmt: skip
    out[rows] = np.minimum(total, 1.0)
    return out


def _tail(log_p, start, step, sizes, lo, hi, block: int = 64) -> np.ndarray:
    """The sum of the probabilities from ``start`` outward by ``step`` to the end of the support,
    ``block`` values at a time, until the next ones no longer move the sum."""
    total = np.zeros(len(start))
    left = np.arange(len(start))
    at = 0
    while len(left):
        x = start[left, None] + step[left, None] * (at + np.arange(block))
        valid = (x >= lo[left, None]) & (x <= hi[left, None])
        s = np.broadcast_to(sizes[left, None], x.shape)
        terms = np.where(valid, np.exp(log_p(np.where(valid, x, lo[left, None]), s)), 0.0)
        total[left] += terms.sum(axis=1)
        last = terms[:, -1]
        going = valid[:, -1] & (last > total[left] * 1e-17)
        left, at = left[going], at + block
    return total


class Groups:
    """The groups ``subgroups`` tests, read from the columns alone (no outcome): each condition,
    and each pair of conditions on two columns, holding at least ``min_cell`` rows and leaving at
    least as many outside. Their count is the number of tests, known before the outcome is read.
    A pair is kept as the two conditions it joins, its rows made only when asked (``mask``): a
    wide table has hundreds of thousands of pairs."""

    def __init__(self, frame: pd.DataFrame, columns: list[str], min_cell: int, p: MiningParams):
        items = _items(frame, columns, min_cell, p)
        self.n = n = len(frame)
        self.masks = np.array([m for _, _, m in items], dtype=bool).reshape(len(items), n)
        names = np.array([c for c, _, _ in items], dtype=object)
        self._crossed = _crossed(self.masks, [np.ones(n)])[0]
        single = np.diagonal(self._crossed)
        i, j = np.triu_indices(len(items), 1)
        pair = (names[i] != names[j]) if len(i) else np.zeros(0, dtype=bool)
        i, j = i[pair], j[pair]
        sizes = np.concatenate([single, self._crossed[i, j]])
        first = np.concatenate([np.arange(len(items)), i])
        second = np.concatenate([np.full(len(items), -1), j])
        kept = (sizes >= min_cell) & (sizes <= n - min_cell)
        self.first, self.second = first[kept], second[kept]
        self.sizes = np.rint(sizes[kept]).astype(np.int64)
        level = [((c, lvl),) for c, lvl, _ in items]
        self.keys = [level[a] if b < 0 else (*level[a], *level[b])
                     for a, b in zip(self.first, self.second, strict=True)]  # fmt: skip

    def __len__(self) -> int:
        return len(self.keys)

    def mask(self, g: int) -> np.ndarray:
        a, b = self.first[g], self.second[g]
        return self.masks[a] if b < 0 else self.masks[a] & self.masks[b]

    def sums(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each group: its rows, the sum of ``y`` on them, and the sum of the squares of ``y``
        about the mean of all rows (read so, the spread of a group and of the rest are as exact
        as a second pass over them gives)."""
        y = np.asarray(y, dtype=float)
        centre = float(y.mean()) if len(y) else 0.0
        shift, square = _crossed(self.masks, [y - centre, (y - centre) ** 2])
        other = np.where(self.second < 0, self.first, self.second)  # one condition: the diagonal
        sums, squares = shift[self.first, other], square[self.first, other]
        return self.sizes, sums + centre * self.sizes, squares


def _crossed(masks: np.ndarray, weights: list[np.ndarray], chunk: int = 4096) -> list[np.ndarray]:
    """For each weight ``w``, the sum of ``w`` on the rows two conditions share, for every pair of
    conditions at once (on its diagonal, on the rows of one), read a block of rows at a time."""
    k, n = masks.shape
    out = [np.zeros((k, k)) for _ in weights]
    for at in range(0, n, chunk):
        block = masks[:, at : at + chunk].astype(np.float64)
        for made, w in zip(out, weights, strict=True):
            made += (block * w[at : at + chunk]) @ block.T
    return out


def subgroups(
    frame: pd.DataFrame,
    columns: list[str],
    target: pd.Series,
    *,
    positive: str | None,
    min_cell: int,
    q: float,
    p: MiningParams,
    seed: int = 0,
    candidates: Groups | None = None,
    searches: int = 1,
) -> dict[str, Any]:
    """Groups of rows, one condition or two on different columns, where the outcome differs from
    the rest: the weighted relative accuracy (the group's share of rows times its difference from
    the whole; Lavrač et al. 2004) and a test against the rest (Fisher exact for a two-class
    outcome, Welch otherwise), with Benjamini-Hochberg over every group tested at ``q``. Each
    group shown carries its bootstrap ``stability`` (the share of draws where it differs from the
    rest in the same direction) and the interval of its difference; the ``p.shown`` strongest
    are given back, of the ``found`` that differ. ``candidates``: the
    ``Groups`` of ``frame``, when they are already made. ``searches``: how many outcomes these
    groups are searched for (each class against the others); each test pays for all of them. All
    the groups are tested at once (``_fisher_two_sided``, ``_welch``): the same tests as
    ``scipy.stats`` gives one by one."""
    held = target.notna().to_numpy()
    if candidates is not None and not held.all():
        candidates = None  # the groups were made on rows the outcome leaves out
    frame, target = frame.loc[held], target[held]
    numeric = pd.api.types.is_numeric_dtype(target) and target.nunique() > 2
    if numeric:
        y = target.astype(float).to_numpy()
    else:
        keys = target.map(cell_key)
        classes = sorted(keys.unique())
        if len(classes) != 2:
            raise MiningRefused("subgroups read a two-class or a numeric outcome")
        counted = positive if positive in classes else classes[-1]
        y = (keys == counted).to_numpy(dtype=float)
    n, whole = len(y), float(y.mean())
    if candidates is None:
        candidates = Groups(frame, columns, min_cell, p)
    sizes, sums, squares = candidates.sums(y)
    if numeric:
        p_values = _welch(sizes, sums, squares, y)
    else:
        p_values = _fisher_two_sided(np.rint(sums).astype(np.int64), sizes, int(y.sum()), n)
    tested: list[dict[str, Any]] = []
    for g, (key, size, total, pv) in enumerate(
        zip(candidates.keys, sizes, sums, p_values, strict=True)
    ):
        if not np.isfinite(pv):
            continue
        mean_inside = total / size
        tested.append(
            {
                "where": {c: lvl for c, lvl in key},
                "rows": int(size),
                "mean" if numeric else "rate": _round(mean_inside),
                "wracc": _round(size / n * (mean_inside - whole)),
                "p_value": float(pv),
                "_group": g,
            }
        )
    adjusted = benjamini_hochberg([t["p_value"] for t in tested], len(tested) * searches)
    for t, a in zip(tested, adjusted, strict=True):
        t["p_adjusted"] = _round(a, 6)
        t["p_value"] = _p(t["p_value"])
    kept = sorted((t for t in tested if t["p_adjusted"] <= q), key=lambda t: -abs(t["wracc"]))
    rng = np.random.default_rng(seed)
    for t in kept[: p.shown]:
        m = candidates.mask(t["_group"])

        def gap(rows: np.ndarray, m=m) -> float:
            inside, rest = y[rows][m[rows]], y[rows][~m[rows]]
            return float(inside.mean() - rest.mean()) if len(inside) and len(rest) else np.nan

        t["stability"], t["difference_interval"] = _bootstrap(gap, n, p.resamples, rng)
    for t in tested:
        t.pop("_group")
    return {
        "method": "subgroups",
        "algorithm": "exhaustive depth 2; weighted relative accuracy; Benjamini-Hochberg",
        "rows_used": n,
        "outcome_kind": "numeric" if numeric else "binary",
        **({} if numeric else {"counted": counted}),
        "whole": _round(whole),
        "tests": len(tested),
        "found": len(kept),
        "subgroups": kept[: p.shown],
        "p_value": [t["p_value"] for t in tested],
    }


# ---- any method, checked the same way ---------------------------------------------------------

Null = Literal["shuffle_columns", "gaussian"]

#: The code that runs in the sandbox around the agent's ``mine(df)``: the observed numbers, then
#: the same numbers on at most ``nulls`` tables with no structure (stopped once every number met
#: ``exceed`` as extreme: ``sequential_p``) and on ``resamples`` bootstrap tables,
#: written as a table of numbers only (no row leaves the sandbox).
HARNESS = """
def step(df):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng({seed})
    key = df.index.name
    if len(df) > {rows}:
        df = df.sample({rows}, random_state={seed})

    def null_of(frame):
        out = frame.copy()
        if "{null}" == "gaussian":
            numbers = frame.select_dtypes("number").dropna()
            if numbers.shape[1]:
                drawn = rng.multivariate_normal(
                    numbers.mean().to_numpy(), np.cov(numbers.to_numpy(), rowvar=False).reshape(
                        numbers.shape[1], numbers.shape[1]), len(frame))
                for j, name in enumerate(numbers.columns):
                    out[name] = drawn[:, j]
            for name in frame.columns.difference(numbers.columns):
                out[name] = rng.permutation(frame[name].to_numpy())
        else:
            for name in frame.columns:
                out[name] = rng.permutation(frame[name].to_numpy())
        return out

    rows = []
    def add(kind, i, frame):
        found = mine(frame)
        rows.append({{"kind": kind, "i": i, **{{str(k): float(v) for k, v in found.items()}}}})

    add("observed", 0, df)
    observed = {{k: v for k, v in rows[0].items() if k not in ("kind", "i")}}
    hits = {{k: 0 for k in observed}}
    for i in range({nulls}):
        add("null", i, null_of(df))
        for k, v in observed.items():
            drawn = rows[-1].get(k)
            if drawn is not None and (drawn >= v if {larger} else drawn <= v):
                hits[k] += 1
        # sequential: no more tables once every number met {exceed} as extreme (its p is known)
        if all(h >= {exceed} for h in hits.values()):
            break
    for i in range({resamples}):
        seed_i = int(rng.integers(1 << 30))
        add("resample", i, df.sample(len(df), replace=True, random_state=seed_i))
    out = pd.DataFrame(rows)
    # the runner reads results by row key: the numbers take the first keys, they are no rows
    out.index = pd.RangeIndex(len(out), name=key)
    return out
"""


def harness_code(
    code: str, *, seed: int, null: Null, rows: int, p: MiningParams, larger: bool = True
) -> str:
    """The agent's code (it defines ``mine(df)`` returning a dict of numbers) with the harness
    that runs it on the table, on tables with no structure and on bootstrap resamples.
    ``larger``: the claim is that the numbers are larger than with no structure (else smaller)."""
    return (
        code
        + "\n"
        + HARNESS.format(
            seed=int(seed),
            rows=int(rows),
            null=null,
            nulls=p.nulls,
            resamples=p.resamples,
            larger=bool(larger),
            exceed=p.exceed,
        )
    )


def judged(numbers: pd.DataFrame, larger: bool = True, exceed: int = 10) -> dict[str, Any]:
    """Each number ``mine`` gave, judged: observed, its value in the tables with no structure
    (mean and 95th percentile; 5th when smaller is the claim), ``null_p`` (``sequential_p`` over
    those tables in the order drawn), and the bootstrap 2.5% and 97.5% with ``stable``, the share
    of resamples beyond the null bar. ``stable`` does not replace ``null_p``: a pattern can be
    reproducible and still no more than chance."""
    observed = numbers[numbers["kind"] == "observed"].iloc[0]
    null = numbers[numbers["kind"] == "null"].sort_values("i")
    boot = numbers[numbers["kind"] == "resample"]
    out: dict[str, Any] = {}
    for name in [c for c in numbers.columns if c not in ("kind", "i")]:
        value = float(observed[name])
        nv = null[name].astype(float).to_numpy()
        bv = boot[name].astype(float).to_numpy()
        if not np.isfinite(value) or not len(nv):
            continue
        bar = float(np.percentile(nv, 95 if larger else 5))
        extreme = (nv >= value) if larger else (nv <= value)
        beyond = (bv > bar) if larger else (bv < bar)
        out[name] = {
            "observed": _round(value),
            "null_mean": _round(nv.mean()),
            "null_bar": _round(bar),
            "null_p": _round(sequential_p(extreme, exceed)[0], 4),
            "nulls_drawn": int(len(nv)),
            "ci_low": _round(np.percentile(bv, 2.5)) if len(bv) else None,
            "ci_high": _round(np.percentile(bv, 97.5)) if len(bv) else None,
            "stable": _round(beyond.mean(), 3) if len(bv) else None,
        }
    return out
