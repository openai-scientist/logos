"""Data mining that code computes, so that a pattern rests on a method and not on what an agent
happened to write: groups of rows (clusters), the dimensions the columns share (components),
rules between levels (association) and groups of rows where an outcome differs (subgroups).

Each method answers with the evidence that says whether the pattern is more than noise, measured
against data that has none: clusters against one Gaussian cloud of the same covariance
(SigClust) and by their stability under resampling (Hennig 2007); components against shuffled
tables (Horn's parallel analysis), each with its own p value; rules and subgroups with an exact
or a Welch test each and the Benjamini-Hochberg procedure over every one tested, the
count of tests given back so the record can count them. A p value from tables with no structure
is drawn sequentially (``sequential_p``): it stops early on noise and goes on far enough on a
strong pattern for its p value to survive the correction over every test the record counts.
Groups of fewer than ``min_cell`` rows are never reported, and no row is ever shown: only counts,
shares, means and the levels a group holds.

Nothing here chooses whether a method suits a question; the agent does, and the result is a
hypothesis. A method that finds nothing says so, with the evidence: no structure is a result.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from logos_data.fdr import benjamini_hochberg

Method = Literal["clusters", "components", "rules", "subgroups"]
METHODS: tuple[str, ...] = ("clusters", "components", "rules", "subgroups")


class MiningRefused(ValueError):
    """A method that cannot run on what it was given (too few rows, no usable column)."""


class MiningParams(BaseModel):
    """The settings of the methods. Each is a cost or a resolution, not a verdict: what a result
    means is read from its null comparison and its test, never from these."""

    k_max: int = Field(6, ge=2)  # the most clusters tried
    sample: int = Field(2000, ge=200)  # rows the clustering fits on (seeded), for its cost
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


def _round(value: float, digits: int = 4) -> float:
    return float(round(float(value), digits))


# ---- the table a method reads -------------------------------------------------------------------


def _numeric_design(
    frame: pd.DataFrame, columns: list[str]
) -> tuple[np.ndarray, list[str], pd.Index]:
    """The columns as standardised numbers: a column typed numeric as it is, any other as its
    levels (one column each); rows with an empty cell are left out. The types are the typed
    table's: nothing is guessed here."""
    parts: list[pd.DataFrame] = []
    for c in columns:
        cells = frame[c]
        if pd.api.types.is_numeric_dtype(cells) and not pd.api.types.is_bool_dtype(cells):
            parts.append(cells.astype(float).rename(c).to_frame())
        else:
            dummies = pd.get_dummies(cells.astype("string"), prefix=c, dtype=float)
            dummies[cells.isna().to_numpy()] = np.nan
            parts.append(dummies)
    if not parts:
        raise MiningRefused("no column to read")
    design = pd.concat(parts, axis=1).dropna()
    keep = design.columns[design.std(ddof=0) > 0]
    design = design[keep]
    if design.shape[1] < 2:
        raise MiningRefused("fewer than two columns vary on the rows that are complete")
    values = (design - design.mean()) / design.std(ddof=0)
    return values.to_numpy(dtype=float), [str(c) for c in design.columns], design.index


def _shuffled(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each column shuffled on its own: every column's distribution kept, their dependence gone."""
    return np.column_stack([rng.permutation(x[:, j]) for j in range(x.shape[1])])


# ---- clusters -----------------------------------------------------------------------------------


def _best_k(
    x: np.ndarray, k_max: int, min_cell: int, seed: int, starts: int = 4
) -> tuple[int, float, np.ndarray]:
    """The k of the highest silhouette (read on at most ``SILHOUETTE_ROWS`` rows, seeded) among
    the splits whose every group holds ``min_cell`` rows or more."""
    best = (0, -1.0, np.zeros(len(x), dtype=int))
    sample = min(len(x), SILHOUETTE_ROWS)
    for k in range(2, min(k_max, len(x) // max(min_cell, 1)) + 1):
        labels = KMeans(k, n_init=starts, random_state=seed).fit_predict(x)
        if np.bincount(labels).min() < min_cell:
            continue
        score = silhouette_score(x, labels, sample_size=sample, random_state=seed)
        if score > best[1]:
            best = (k, float(score), labels)
    return best


#: rows the silhouette is read on: its cost grows with the square of the rows
SILHOUETTE_ROWS = 1000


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
    against one Gaussian cloud of the same covariance (``null_p``: the share of such clouds whose
    best silhouette is as high), and
    each cluster by its stability, the mean Jaccard of its best match in bootstrap fits (Hennig
    2007 reads under 0.6 as not a real group, over 0.75 as stable). ``profile``: per cluster, each
    column's mean in standard deviations from the whole (a categorical level as its share)."""
    x, names, index = _numeric_design(frame, columns)
    rng = np.random.default_rng(seed)
    if len(x) > p.sample:
        x = x[np.sort(rng.choice(len(x), p.sample, replace=False))]
    if len(x) < 4 * min_cell:
        raise MiningRefused(f"{len(x)} complete rows: too few to look for groups")
    k, score, labels = _best_k(x, p.k_max, min_cell, seed)
    if k == 0:
        raise MiningRefused(f"no split into groups of at least {min_cell} rows")
    # the null is one elliptical cloud with the table's covariance (SigClust, Liu et al. 2008):
    # shuffling columns would keep each column's own modes, and with them clusters
    # the null is fitted exactly as the table is: fewer starts would lower its silhouettes and
    # call noise a structure
    cov = np.cov(x, rowvar=False)
    null: list[float] = []

    def drawn():
        for _ in range(p.nulls):
            cloud = rng.multivariate_normal(np.zeros(x.shape[1]), cov, len(x))
            null.append(_best_k(cloud, p.k_max, min_cell, seed)[1])
            yield null[-1] >= score

    null_p, _ = sequential_p(drawn(), p.exceed)
    stability = np.zeros(k)
    for _ in range(p.resamples):
        drawn = rng.choice(len(x), len(x), replace=True)
        start = np.vstack([x[labels == c].mean(axis=0) for c in range(k)])
        again = KMeans(k, init=start, n_init=1, random_state=seed).fit_predict(x[drawn])
        for c in range(k):
            mine = labels[drawn] == c
            stability[c] += max(_jaccard(mine, again == d) for d in range(k))
    stability /= p.resamples
    groups = []
    for c in range(k):
        rows = labels == c
        centre = x[rows].mean(axis=0)
        order = np.argsort(-np.abs(centre))[:5]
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
    x, names, _ = _numeric_design(frame, columns)
    if len(x) < 4 * min_cell:
        raise MiningRefused(f"{len(x)} complete rows: too few for components")
    rng = np.random.default_rng(seed)
    if len(x) > p.sample:
        x = x[np.sort(rng.choice(len(x), p.sample, replace=False))]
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
        top = np.argsort(-np.abs(vectors[:, i]))[:5]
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
        if pd.api.types.is_numeric_dtype(cells) and not pd.api.types.is_bool_dtype(cells) and many:
            binned = pd.qcut(cells.astype(float), p.bins, duplicates="drop")
            levels = binned.astype("string")
        else:
            levels = cells.astype("string")
        counts = levels.value_counts()
        if len(counts) > p.levels_max:
            counts = counts.iloc[: p.levels_max]
        for level, n in counts.items():
            if n >= min_cell:
                out.append((c, str(level), (levels == level).fillna(False).to_numpy()))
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
    the Benjamini-Hochberg procedure over every rule tested at ``q``. A rule of a level with
    itself or of two levels of one column is not tested. Each rule shown carries its bootstrap
    ``stability`` (the share of draws where its lift stays above 1) and the interval of its log
    lift."""
    items = _items(frame, columns, min_cell, p)
    n = len(frame)
    tested: list[dict[str, Any]] = []
    for ca, la, a in items:
        for cb, lb, b in items:
            if ca == cb:
                continue
            both = int((a & b).sum())
            if both < min_cell:
                continue
            na, nb = int(a.sum()), int(b.sum())
            table = [[both, na - both], [nb - both, n - na - nb + both]]
            _, pv = stats.fisher_exact(table, alternative="greater")
            tested.append(
                {
                    "if": {ca: la},
                    "then": {cb: lb},
                    "rows": both,
                    "support": _round(both / n),
                    "confidence": _round(both / na),
                    "lift": _round((both / na) / (nb / n), 3),
                    "p_value": float(pv),
                    "_masks": (a, b),
                }
            )
    adjusted = benjamini_hochberg([r["p_value"] for r in tested])
    for r, a in zip(tested, adjusted, strict=True):
        r["p_adjusted"] = _round(a, 6)
        r["p_value"] = _round(r["p_value"], 6)
    kept = sorted(
        (r for r in tested if r["p_adjusted"] <= q and r["lift"] > 1),
        key=lambda r: (-r["lift"], r["p_adjusted"]),
    )
    rng = np.random.default_rng(seed)
    for r in kept[: p.shown]:
        a, b = r["_masks"]

        def log_lift(rows: np.ndarray, a=a, b=b) -> float:
            na, nb, both = a[rows].sum(), b[rows].sum(), (a[rows] & b[rows]).sum()
            return float(np.log((both * len(rows)) / (na * nb))) if both and na and nb else np.nan

        r["stability"], r["log_lift_interval"] = _bootstrap(log_lift, n, p.resamples, rng)
    for r in tested:
        r.pop("_masks")
    return {
        "method": "rules",
        "algorithm": "pairwise rules; one-sided Fisher exact test; Benjamini-Hochberg",
        "rows_used": n,
        "conditions": len(items),
        "tests": len(tested),
        "found": len(kept),
        "rules": kept[: p.shown],
        "p_value": [r["p_value"] for r in tested],
    }


def subgroup_conditions(
    frame: pd.DataFrame, columns: list[str], min_cell: int, p: MiningParams
) -> list[tuple[tuple[tuple[str, str], ...], np.ndarray]]:
    """The groups ``subgroups`` tests, read from the columns alone (no outcome): each condition,
    and each pair of conditions on two columns, holding at least ``min_cell`` rows and leaving at
    least as many outside. Their count is the number of tests, known before the outcome is read."""
    items = _items(frame, columns, min_cell, p)
    out = [(((c, lvl),), m) for c, lvl, m in items]
    for i, (ca, la, a) in enumerate(items):
        for cb, lb, b in items[i + 1 :]:
            if ca != cb:
                out.append((((ca, la), (cb, lb)), a & b))
    n = len(frame)
    return [(key, m) for key, m in out if min_cell <= int(m.sum()) <= n - min_cell]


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
) -> dict[str, Any]:
    """Groups of rows, one condition or two on different columns, where the outcome differs from
    the rest: the weighted relative accuracy (the group's share of rows times its difference from
    the whole; Lavrač et al. 2004) and a test against the rest (Fisher exact for a two-class
    outcome, Welch otherwise), with Benjamini-Hochberg over every group tested at ``q``. Each
    group shown carries its bootstrap ``stability`` (the share of draws where it differs from the
    rest in the same direction) and the interval of its difference."""
    held = target.notna().to_numpy()
    frame, target = frame.loc[held], target[held]
    numeric = pd.api.types.is_numeric_dtype(target) and target.nunique() > 2
    if numeric:
        y = target.astype(float).to_numpy()
    else:
        classes = sorted(target.astype(str).unique())
        if len(classes) != 2:
            raise MiningRefused("subgroups read a two-class or a numeric outcome")
        pos = positive if positive in classes else classes[-1]
        y = (target.astype(str) == pos).to_numpy(dtype=float)
    n, whole = len(y), float(y.mean())
    candidates = subgroup_conditions(frame, columns, min_cell, p)
    tested: list[dict[str, Any]] = []
    for key, m in candidates:
        size = int(m.sum())
        inside, rest = y[m], y[~m]
        if numeric:
            pv = stats.ttest_ind(inside, rest, equal_var=False).pvalue
        else:
            k = int(inside.sum())
            r = int(rest.sum())
            pv = stats.fisher_exact([[k, size - k], [r, n - size - r]]).pvalue
        if not np.isfinite(pv):
            continue
        tested.append(
            {
                "where": {c: lvl for c, lvl in key},
                "rows": size,
                "mean" if numeric else "rate": _round(inside.mean()),
                "wracc": _round(size / n * (inside.mean() - whole)),
                "p_value": float(pv),
                "_mask": m,
            }
        )
    adjusted = benjamini_hochberg([t["p_value"] for t in tested])
    for t, a in zip(tested, adjusted, strict=True):
        t["p_adjusted"] = _round(a, 6)
        t["p_value"] = _round(t["p_value"], 6)
    kept = sorted((t for t in tested if t["p_adjusted"] <= q), key=lambda t: -abs(t["wracc"]))
    rng = np.random.default_rng(seed)
    for t in kept[: p.shown]:
        m = t["_mask"]

        def gap(rows: np.ndarray, m=m) -> float:
            inside, rest = y[rows][m[rows]], y[rows][~m[rows]]
            return float(inside.mean() - rest.mean()) if len(inside) and len(rest) else np.nan

        t["stability"], t["difference_interval"] = _bootstrap(gap, n, p.resamples, rng)
    for t in tested:
        t.pop("_mask")
    return {
        "method": "subgroups",
        "algorithm": "exhaustive depth 2; weighted relative accuracy; Benjamini-Hochberg",
        "rows_used": n,
        "outcome_kind": "numeric" if numeric else "binary",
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
