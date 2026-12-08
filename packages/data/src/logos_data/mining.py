"""Data mining that code computes, so that a pattern rests on a method and not on what an agent
happened to write: groups of rows (clusters), the dimensions the columns share (components),
rules between levels (association) and groups of rows where an outcome differs (subgroups).

Each method answers with the evidence that says whether the pattern is more than noise, measured
against data that has none: clusters against one Gaussian cloud of the same covariance
(SigClust) and by their stability under resampling (Hennig 2007); components against shuffled
tables (Horn's parallel analysis); rules and subgroups with an exact or a Welch test each and
the Benjamini-Hochberg procedure over every one tested, the
count of tests given back so the record can count them. Groups of fewer than ``min_cell`` rows are
never reported, and no row is ever shown: only counts, shares, means and the levels a group holds.

Nothing here chooses whether a method suits a question; the agent does, and the result is a
hypothesis. A method that finds nothing says so, with the evidence: no structure is a result.
"""

from __future__ import annotations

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
    nulls: int = Field(19, ge=5)  # shuffled tables per null comparison: p >= 1/(nulls+1)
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
    clouds = (rng.multivariate_normal(np.zeros(x.shape[1]), cov, len(x)) for _ in range(p.nulls))
    null = [_best_k(cloud, p.k_max, min_cell, seed)[1] for cloud in clouds]
    null_p = (1 + sum(s >= score for s in null)) / (1 + len(null))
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


def rules(
    frame: pd.DataFrame, columns: list[str], *, seed: int, min_cell: int, q: float, p: MiningParams
) -> dict[str, Any]:
    """Rules ``A -> B`` between conditions of two different columns: support, confidence and
    lift, each with the one-sided Fisher exact test that B is more frequent where A holds, and
    the Benjamini-Hochberg procedure over every rule tested at ``q``. A rule of a level with
    itself or of two levels of one column is not tested."""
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
) -> dict[str, Any]:
    """Groups of rows, one condition or two on different columns, where the outcome differs from
    the rest: the weighted relative accuracy (the group's share of rows times its difference from
    the whole; Lavrač et al. 2004) and a test against the rest (Fisher exact for a two-class
    outcome, Welch otherwise), with Benjamini-Hochberg over every group tested at ``q``."""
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
            }
        )
    adjusted = benjamini_hochberg([t["p_value"] for t in tested])
    for t, a in zip(tested, adjusted, strict=True):
        t["p_adjusted"] = _round(a, 6)
        t["p_value"] = _round(t["p_value"], 6)
    kept = sorted((t for t in tested if t["p_adjusted"] <= q), key=lambda t: -abs(t["wracc"]))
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
#: the same numbers on ``nulls`` tables with no structure and on ``resamples`` bootstrap tables,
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
    for i in range({nulls}):
        add("null", i, null_of(df))
    for i in range({resamples}):
        seed_i = int(rng.integers(1 << 30))
        add("resample", i, df.sample(len(df), replace=True, random_state=seed_i))
    out = pd.DataFrame(rows)
    # the runner reads results by row key: the numbers take the first keys, they are no rows
    out.index = pd.RangeIndex(len(out), name=key)
    return out
"""


def harness_code(code: str, *, seed: int, null: Null, rows: int, p: MiningParams) -> str:
    """The agent's code (it defines ``mine(df)`` returning a dict of numbers) with the harness
    that runs it on the table, on tables with no structure and on bootstrap resamples."""
    return (
        code
        + "\n"
        + HARNESS.format(
            seed=int(seed), rows=int(rows), null=null, nulls=p.nulls, resamples=p.resamples
        )
    )


def judged(numbers: pd.DataFrame, larger: bool = True) -> dict[str, Any]:
    """Each number ``mine`` gave, judged: observed, its value in the tables with no structure
    (mean and 95th percentile; 5th when smaller is the claim), ``null_p`` (the share of those
    as extreme, counting the observed: ``(1 + k) / (1 + nulls)``), and the bootstrap 2.5% and
    97.5% with ``stable``, the share of resamples beyond the null bar."""
    observed = numbers[numbers["kind"] == "observed"].iloc[0]
    null = numbers[numbers["kind"] == "null"]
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
            "null_p": _round((1 + int(extreme.sum())) / (1 + len(nv)), 4),
            "ci_low": _round(np.percentile(bv, 2.5)) if len(bv) else None,
            "ci_high": _round(np.percentile(bv, 97.5)) if len(bv) else None,
            "stable": _round(beyond.mean(), 3) if len(bv) else None,
        }
    return out
