"""Detectors wrapped from libraries, not rewritten: the minimum covariance determinant
(``sklearn.covariance.MinCovDet``) and the isolation forest (``sklearn.ensemble``) for rows far
from the rest, and PELT (``ruptures``, BSD-2) for change points along the row order.

The indices of careless responding are written here, since the package that holds them
(``careless``) is R: the longest run of one answer (longstring), the intra-individual response
variability (IRV, the standard deviation of one person's answers) and the Mahalanobis distance
of a response pattern, after Curran 2016 and Dunn et al. 2018. They read a block of questions
answered on one scale (at least ``item_block_min`` columns of whole numbers with the same few
levels).

Each function returns the row positions it flags with what it computed; the suite turns them into
findings with counts only. None reads the outcome."""

from __future__ import annotations

import inspect
import math
import threading
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import _robust_covariance
from threadpoolctl import threadpool_limits

from logos_data.params import Params
from logos_dataset.mining import FIT_ROWS, MEMORY, available_cpus

#: The sizes these detectors read are fields of ``Params``, which each detector takes as ``p``.


class NotApplicable(ValueError):
    """The table holds nothing this detector reads; the message is the reason code."""


@dataclass
class Flagged:
    positions: np.ndarray
    used_rows: int
    columns: list[str]
    statistics: dict = field(default_factory=dict)


def _complete(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    values = frame[columns].to_numpy(dtype=float)
    keep = ~np.isnan(values).any(axis=1)
    return values[keep], np.flatnonzero(keep)


def outlier_columns(
    frame: pd.DataFrame, numeric: list[str], max_columns: int = 20, *, p: Params | None = None
) -> list[str]:
    """The numeric columns a multivariate detector reads: at least ``outlier_min_distinct``
    distinct values and a spread, the ones with the most distinct values first."""
    distinct = {c: frame[c].nunique() for c in numeric}
    least = (p or Params()).outlier_min_distinct
    kept = [c for c in numeric if distinct[c] >= least and frame[c].std(skipna=True) > 0]
    return sorted(kept, key=lambda c: -distinct[c])[:max_columns]


def _learnt_from(n: int, seed: int) -> np.ndarray | None:
    """The positions of the rows a fit learns from, in order; None when it learns from all."""
    if n <= FIT_ROWS:
        return None
    return np.sort(np.random.default_rng(seed).choice(n, FIT_ROWS, replace=False))


def mcd_outliers(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    seed: int,
    alpha: float = 0.001,
    p: Params | None = None,
) -> Flagged:
    """Rows whose robust squared Mahalanobis distance passes the chi-square quantile 1 - alpha.
    Past ``FIT_ROWS`` rows the usual shape is learnt on a seeded sample (``fit_rows`` says how
    many) and every complete row is measured against it."""
    p = p or Params()
    if len(columns) < 2:
        raise NotApplicable("too_few_columns")
    values, rows = _complete(frame, columns)
    if len(values) < p.covariance_rows_per_column * len(columns) + p.covariance_extra_rows:
        raise NotApplicable("too_few_rows")
    learnt = _learnt_from(len(values), seed)
    model, _ = _min_cov_det(values if learnt is None else values[learnt], seed)
    distance = model.mahalanobis(values)
    cut = float(stats.chi2.ppf(1 - alpha, len(columns)))
    return Flagged(rows[distance > cut], len(values), columns,
                   {"cutoff": round(cut, 6),
                    **({} if learnt is None else {"fit_rows": len(learnt)})})  # fmt: skip


#: the FastMCD fit running on this thread (``_min_cov_det``): its subsets read beforehand
#: (``plan``) and the threads its other stages run on (``pool``)
_PLANNED = threading.local()


@dataclass
class _Subset:
    rows: np.ndarray
    asked: tuple  # n_support, n_trials, select and n_iter, as fast_mcd passes them
    before: tuple  # the state of the random numbers when sklearn reaches this subset
    after: tuple  # and once its trials have drawn theirs
    made: Any = None


def _same_state(a: tuple, b: tuple) -> bool:
    return all(
        np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
        for x, y in zip(a, b, strict=True)
    )


def _select_candidates(*args: Any, **kwargs: Any) -> Any:
    """sklearn's ``select_candidates``. Inside ``_min_cov_det``: a subset read beforehand (the
    same rows, the same random numbers) is given back, and a call from given estimates runs its
    trials at once; any other call runs as it is."""
    pool = getattr(_PLANNED, "pool", None)
    if pool is None:
        return _SELECT(*args, **kwargs)
    bound = _SIGNATURE.bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    if isinstance(a["n_trials"], tuple):
        return _from_estimates(pool, a)
    plan, x, draw = _PLANNED.plan, a["X"], a["random_state"]
    if plan and isinstance(draw, np.random.RandomState):
        here = plan[0]
        if (
            here.made is not None
            and here.asked == (a["n_support"], a["n_trials"], a["select"], a["n_iter"])
            and here.rows.shape == x.shape
            and _same_state(draw.get_state(), here.before)
            and np.array_equal(here.rows, x)
        ):
            plan.pop(0)
            draw.set_state(here.after)
            _PLANNED.used += 1
            return here.made
    return _SELECT(*args, **kwargs)


def _from_estimates(pool: ThreadPoolExecutor, a: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """``select_candidates`` from given estimates: each trial is a c-step of its own that draws no
    random number, so they run at once; the best are chosen as sklearn chooses them."""
    locations, covariances = a["n_trials"]

    def one(j: int) -> tuple:
        return _robust_covariance._c_step(
            a["X"], a["n_support"], remaining_iterations=a["n_iter"],
            initial_estimates=(locations[j], covariances[j]), verbose=a["verbose"],
            cov_computation_method=a["cov_computation_method"], random_state=a["random_state"],
        )  # fmt: skip

    # each trial holds about four copies of the rows (centred, their product with the precision,
    # its support's rows): on many rows, as many trials at once as ``MEMORY`` allows
    trials = list(range(locations.shape[0]))
    at_once = max(1, int(MEMORY // max(4 * a["X"].nbytes, 1)))
    found = [f for i in range(0, len(trials), at_once)
             for f in pool.map(one, trials[i : i + at_once])]  # fmt: skip
    locs, covs, dets, supports, ds = zip(*found, strict=True)
    best = np.argsort(dets)[: a["select"]]
    return (np.asarray(locs)[best], np.asarray(covs)[best], np.asarray(supports)[best],
            np.asarray(ds)[best])  # fmt: skip


def _min_cov_det(values: np.ndarray, seed: int) -> tuple[Any, int]:
    """``MinCovDet(random_state=seed).fit(values)``, its stages run side by side.

    FastMCD (Rousseeuw and Van Driessen 1999) splits the rows into subsets of about 300 and looks
    for the best candidates in each, one subset after the other, with the random numbers of one
    generator; it then improves the best of them on 1,500 rows, then on all, one after the other.
    Here the numbers each subset would draw are found first (a subset's trials draw one
    permutation each, nothing else) and the subsets are read at once on threads; sklearn then runs
    as always and is handed each subset's answer when it reaches it with the same rows and the
    same random numbers, and the candidates it improves, which draw no random number, are improved
    at once. Also how many subsets were read side by side."""
    from sklearn.covariance import MinCovDet, empirical_covariance

    n, d = values.shape
    plan: list[_Subset] = []
    if n > 500 and d > 1:
        draw = np.random.RandomState(seed)  # what ``check_random_state(seed)`` gives sklearn
        support = min(math.ceil(0.5 * (n + d + 1)), n)
        subsets = n // 300
        size = n // subsets
        shuffled = draw.permutation(n)
        trials = max(10, 500 // subsets)
        h = math.ceil(size * (support / float(n)))
        for i in range(subsets):
            before = draw.get_state()
            for _ in range(trials):
                draw.permutation(size)
            rows = values[shuffled[i * size : (i + 1) * size]]
            plan.append(_Subset(rows, (h, trials, 10, 2), before, draw.get_state()))

    def read(subset: _Subset) -> None:
        mine = np.random.RandomState()
        mine.set_state(subset.before)
        subset.made = _SELECT(
            subset.rows, h, trials, select=10, n_iter=2,
            cov_computation_method=empirical_covariance, random_state=mine,
        )  # fmt: skip

    # the threads read the same warning filters while they run
    with warnings.catch_warnings(), _one_blas_thread(), ThreadPoolExecutor(FITS) as pool:
        warnings.simplefilter("ignore")
        list(pool.map(read, plan))
        _PLANNED.plan, _PLANNED.pool, _PLANNED.used = plan, pool, 0
        try:
            model = MinCovDet(random_state=seed).fit(values)
        finally:
            used, _PLANNED.plan, _PLANNED.pool = _PLANNED.used, None, None
    return model, used


#: the threads of one fit: a fit gains little from several threads of its own
FITS = max(1, min(16, available_cpus()))

#: the fits running side by side now, and the BLAS setting the first of them found
_BLAS_LOCK = threading.Lock()
_BLAS: dict[str, Any] = {"users": 0, "limit": None}


@contextmanager
def _one_blas_thread() -> Iterator[None]:
    """One BLAS thread for each fit while any fit runs side by side. The BLAS library has one
    setting for the whole process, so it cannot be set in each worker: the first fit sets it, the
    last one to end gives back what it was, and fits that overlap never leave it at one thread."""
    with _BLAS_LOCK:
        if _BLAS["users"] == 0:
            _BLAS["limit"] = threadpool_limits(1, user_api="blas")
        _BLAS["users"] += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _BLAS["users"] -= 1
            if _BLAS["users"] == 0:
                _BLAS["limit"].restore_original_limits()
                _BLAS["limit"] = None


def isolation_outliers(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    seed: int,
    score_max: float = -0.65,
    p: Params | None = None,
) -> Flagged:
    """Rows whose isolation forest score is below ``score_max`` (the forest's own scale, from -1,
    isolated at once, to 0)."""
    p = p or Params()
    from sklearn.ensemble import IsolationForest

    if len(columns) < 2:
        raise NotApplicable("too_few_columns")
    values, rows = _complete(frame, columns)
    if len(values) < p.isolation_min_rows:
        raise NotApplicable("too_few_rows")
    forest = IsolationForest(n_estimators=p.isolation_trees, random_state=seed).fit(values)
    score = forest.score_samples(values)
    return Flagged(rows[score < score_max], len(values), columns, {"score_max": score_max})


class _PrefixSums:
    """The squared deviation from the mean of any stretch of a series, read from running sums.

    ``ruptures`` computes the variance of every stretch it tries from the cells again, which is
    most of the time of a check; its PELT is given this cost instead and tries the same ones."""

    def fit(self, signal: np.ndarray) -> _PrefixSums:
        self.signal = signal
        x = signal.ravel()
        self.sums = [0.0, *np.cumsum(x).tolist()]
        self.squares = [0.0, *np.cumsum(x * x).tolist()]
        return self

    def error(self, start: int, end: int) -> float:
        total = self.sums[end] - self.sums[start]
        return self.squares[end] - self.squares[start] - total * total / (end - start)


def change_points(
    series: pd.Series, *, penalty_per_log_n: float = 3.0, p: Params | None = None
) -> list[int]:
    """The row positions where the mean of ``series`` changes along the row order (PELT on the
    series scaled by its noise, read from the differences of neighbours; the penalty is
    ``penalty_per_log_n`` times log n). Empty cells are left out of the order."""
    import ruptures

    p = p or Params()
    filled = series.astype(float)
    positions = np.flatnonzero(filled.notna().to_numpy())
    x = filled.to_numpy()[positions]
    n = len(x)
    if n < p.change_min_rows:
        raise NotApplicable("too_few_rows")
    noise = float(np.std(np.diff(x))) / math.sqrt(2)
    if noise == 0:
        raise NotApplicable("no_noise")
    scaled = ((x - np.median(x)) / noise).reshape(-1, 1)
    # candidate positions every step rows: about ``change_candidates`` of them
    step = max(p.change_min_step, n // p.change_candidates)
    algo = ruptures.Pelt(model="l2", min_size=max(p.change_min_size, step), jump=step)
    algo.cost = _PrefixSums()
    breaks = algo.fit(scaled).predict(pen=penalty_per_log_n * math.log(n))[:-1]
    return [int(positions[b]) for b in breaks]


# ---- careless responding ------------------------------------------------------------------------


def item_block(frame: pd.DataFrame, numeric: list[str], *, p: Params | None = None) -> list[str]:
    """The largest set of at least ``item_block_min`` columns of whole numbers that share one scale
    of ``item_min_levels`` to ``item_max_levels`` levels (the same lowest and highest answer), in
    the table's order."""
    p = p or Params()
    scales: dict[tuple[float, float], list[str]] = {}
    for name in numeric:
        values = frame[name].dropna().astype(float)
        if values.empty or not (values == np.round(values)).all():
            continue
        low, high = float(values.min()), float(values.max())
        if p.item_min_levels <= high - low + 1 <= p.item_max_levels:
            scales.setdefault((low, high), []).append(name)
    best = max(scales.values(), key=len, default=[])
    if len(best) < p.item_block_min:
        raise NotApplicable("no_item_block")
    return best


def longstring(values: np.ndarray) -> np.ndarray:
    """The longest run of one answer in each row (a missing answer ends a run)."""
    out = np.zeros(len(values), dtype=int)
    for i, row in enumerate(values):
        best = run = 0
        previous = None
        for v in row:
            if np.isnan(v):
                run, previous = 0, None
                continue
            run = run + 1 if v == previous else 1
            previous = v
            best = max(best, run)
        out[i] = best
    return out


def response_variability(values: np.ndarray) -> np.ndarray:
    """The standard deviation of each row's answers (Dunn et al. 2018)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanstd(values, axis=1)


def careless(
    frame: pd.DataFrame,
    items: list[str],
    *,
    longstring_share: float = 0.8,
    irv_max: float = 0.35,
    alpha: float = 0.001,
    p: Params | None = None,
) -> dict[str, Flagged]:
    """The three indices on the block ``items``: rows whose longstring reaches ``longstring_share``
    of the items, rows whose IRV is at most ``irv_max`` (one answer for nearly every question),
    and rows whose Mahalanobis distance passes the chi-square quantile 1 - alpha (a pattern unlike
    the others', as random answers give)."""
    p = p or Params()
    values = frame[items].to_numpy(dtype=float)
    answered = np.flatnonzero((~np.isnan(values)).sum(axis=1) >= p.item_block_min)
    block = values[answered]
    run_cut = max(p.item_block_min, math.ceil(longstring_share * len(items)))
    runs = longstring(block)
    spread = response_variability(block)
    complete, rows = _complete(frame, items)
    distance_rows = np.array([], dtype=int)
    cut = float(stats.chi2.ppf(1 - alpha, len(items)))
    if len(complete) > len(items) + p.covariance_extra_rows:
        centred = complete - complete.mean(axis=0)
        inverse = np.linalg.pinv(np.cov(complete, rowvar=False))
        distance = np.einsum("ij,jk,ik->i", centred, inverse, centred)
        distance_rows = rows[distance > cut]
    return {
        "longstring": Flagged(answered[runs >= run_cut], len(block), items, {"cutoff": run_cut}),
        "irv": Flagged(answered[spread <= irv_max], len(block), items, {"cutoff": irv_max}),
        "mahalanobis": Flagged(distance_rows, len(complete), items, {"cutoff": round(cut, 6)}),
    }


# FastMCD reaches its subsets through this name: each call goes through ``_select_candidates``,
# which runs sklearn's own unless the call was planned (``_min_cov_det``)
_SELECT = getattr(
    _robust_covariance.select_candidates, "plain", _robust_covariance.select_candidates
)
_SIGNATURE = inspect.signature(_SELECT)
_select_candidates.plain = _SELECT  # type: ignore[attr-defined]  # read again on a reload
_robust_covariance.select_candidates = _select_candidates
