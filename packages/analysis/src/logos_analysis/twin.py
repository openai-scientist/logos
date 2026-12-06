"""A twin of a table, built only from released aggregates.

The aggregates are the answer of the ``relations`` table operation: per column the quantiles p1 to
p99 (numeric) or the level counts (categorical), the number of complete rows, and the rank
correlations among the columns asked as related. The twin draws each column from its marginal and
joins the related columns with a Gaussian copula. A column outside the correlation, such as the
outcome, is independent of every other column. The twin has the cell form a runner reads from a
CSV: one text column per released column and no missing cell."""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import DataCard, DataSource, Summary, ValueLabel, Variable
from logos_tables.masks import number_text
from scipy import stats

Answer = dict[str, Any]

#: A numeric column with a measure of nominal or ordinal that holds whole numbers across at most
#: this many values is a coded category; a wider one is read as a scale.
CODED_LEVELS_MAX = 50
#: The grid of uniform draws that stands for the released distribution when the twin is compared
#: with it.
_IDEAL_GRID = 20_000
_EIGENVALUE_FLOOR = 1e-6
#: A numeric column whose released quantiles take fewer distinct values than this has heavy ties,
#: like a category.
_FEW_DISTINCT = 20
#: Rows of the fixed draw that calibrates the latent correlation of a pair with discrete margins,
#: the seed of that draw, and the tolerance and step limit of the search.
_CALIBRATION_ROWS = 50_000
_CALIBRATION_SEED = 20251027
_CALIBRATION_TOLERANCE = 1e-4
_CALIBRATION_STEPS = 40
_LATENT_LIMIT = 0.999


def _merged_label(merged: dict) -> str:
    return f"<{merged['levels']} levels below min_cell>"


def _released_levels(column: dict, min_cell: int) -> tuple[list[str], list[float]]:
    """The labels of a categorical release, the merged group last, and a weight for each.

    A merged group whose count is hidden weighs half of ``min_cell``, as the group is known to
    hold fewer rows than ``min_cell`` in each level."""
    labels = [str(level["label"]) for level in column["levels"]]
    weights = [float(level["count"]) for level in column["levels"]]
    merged = column.get("merged")
    if merged:
        labels.append(_merged_label(merged))
        weights.append(float(merged["count"]) if merged["count"] is not None else min_cell / 2)
    return labels, weights


def _is_coded(column: dict, measure: str | None) -> bool:
    quantiles = column["quantiles"]
    if measure not in ("nominal", "ordinal") or not column["integer"] or quantiles is None:
        return False
    values = quantiles["values"]
    return values[-1] - values[0] < CODED_LEVELS_MAX


def release_kind(row: dict[str, Any]) -> str:
    """The kind a release reads a dictionary column as: ``numeric`` for a number that measures an
    amount or an order, ``categorical`` for text and for numbers that only name a category (a
    nominal measure, such as course or country codes). A mean of codes means nothing, so their
    labels are released and the column enters a model as indicators."""
    if row.get("type") == "numeric" and row.get("measure") != "nominal":
        return "numeric"
    return "categorical"


def twin_card(answer: dict, dictionary: list[dict], min_cell: int) -> DataCard:
    """The data card of a twin, one variable per column of the release.

    The measure of a variable is the dictionary's (``measure``), so a program compiles on the twin
    exactly when it compiles on the data card of the real table. A numeric release with no
    dictionary measure is a scale. A categorical release is nominal unless the dictionary says
    ordinal; its values are the released labels with their counts, the merged group as one label
    ``<k levels below min_cell>``.

    A numeric release whose dictionary measure is nominal or ordinal and whose values are whole
    numbers across a narrow range (a 0-10 rating) keeps that measure: the card lists the numbers
    from the lowest to the highest released value as ordered levels with no count, so
    ``build_analysis`` reads the column as a category in numeric order, as the real card does. The
    families that need a number (linear regression) then refuse it with ``levels`` on the twin as
    on the real data; the ones that rank levels by their position accept it. Any other numeric
    release is a scale whose summary comes from the released quantiles (min and max are p1 and
    p99)."""
    measures = {str(row["column"]): row.get("measure") for row in dictionary}
    complete = int(answer["complete"])
    variables: list[Variable] = []
    for position, (name, column) in enumerate(answer["columns"].items()):
        measure = measures.get(name)
        if column["kind"] == "categorical":
            labels, _ = _released_levels(column, min_cell)
            counts = [level["count"] for level in column["levels"]]
            if column.get("merged"):
                counts.append(column["merged"]["count"])
            variables.append(
                Variable(
                    name=name,
                    position=position,
                    type="string",
                    measure="ordinal" if measure == "ordinal" else "nominal",
                    measure_source="code",
                    values=[
                        ValueLabel(value=v, count=c) for v, c in zip(labels, counts, strict=True)
                    ],
                    values_source="code",
                    summary=Summary(
                        n_valid=complete,
                        n_missing=0,
                        n_distinct=len(labels),
                    ),
                )
            )
            continue
        quantiles = column["quantiles"]
        if quantiles is None:
            raise ValueError(f"column {name!r} has no released quantiles; no twin can be drawn")
        points = dict(zip(quantiles["levels"], quantiles["values"], strict=True))
        coded = _is_coded(column, measure)
        low, high = int(quantiles["values"][0]), int(quantiles["values"][-1])
        variables.append(
            Variable(
                name=name,
                position=position,
                type="numeric",
                measure=measure if coded else "scale",
                measure_source="code",
                values=[ValueLabel(value=str(v)) for v in range(low, high + 1)] if coded else [],
                values_source="code" if coded else None,
                summary=Summary(
                    n_valid=complete,
                    n_missing=0,
                    n_distinct=high - low + 1 if coded else None,
                    mean=column["mean"],
                    sd=column["sd"],
                    min=points[0.01],
                    p25=points[0.25],
                    median=points[0.5],
                    p75=points[0.75],
                    max=points[0.99],
                ),
            )
        )
    return DataCard(
        title="twin",
        n_rows=complete,
        n_columns=len(variables),
        min_cell=min_cell,
        source=DataSource(filename="twin", format="csv", sha256="0" * 64),
        variables=variables,
    )


#: The quantile levels a release gives a numeric column, p1 to p99.
_QUANTILE_LEVELS = [round(i / 100, 2) for i in range(1, 100)]


def _range_of(name: str, checks: list[dict], row: dict) -> tuple[float, float] | None:
    """The ``[low, high]`` the data checks state for ``name`` (a ``range`` check with both ends),
    else the range of the coding of its ordered labels in the dictionary; None without one."""
    for check in checks:
        params = check.get("params") or {}
        if check.get("kind") == "range" and list(check.get("columns") or []) == [name]:
            low, high = params.get("min"), params.get("max")
            if low is not None and high is not None and float(high) > float(low):
                return float(low), float(high)
    span = (row.get("order_coding") or {}).get("range") or {}
    low, high = span.get("min"), span.get("max")
    if low is not None and high is not None and float(high) > float(low):
        return float(low), float(high)
    return None


def _labels_of(name: str, checks: list[dict], row: dict) -> list[str]:
    """The labels the data checks allow for ``name`` (a ``levels`` check), else the coded labels of
    the dictionary."""
    for check in checks:
        if check.get("kind") == "levels" and list(check.get("columns") or []) == [name]:
            allowed = (check.get("params") or {}).get("allowed") or []
            if allowed:
                return [str(v) for v in allowed]
    return [str(x["label"]) for x in (row.get("order_coding") or {}).get("labels") or []]


def synthetic_column(name: str, checks: list[dict], row: dict, complete: int) -> dict:
    """A released column for an outcome that no release may read before the lock, made from what
    the data checks and the dictionary say of the column and from none of its values.

    With a range ``[low, high]`` the column is normal, its mean the middle of the range and its sd
    a sixth of the range, its quantiles clipped to the range (whole numbers when both ends are).
    Without a range it is categorical over the allowed labels, each with the same count. A column
    with neither cannot be drawn, and the error says so."""
    if span := _range_of(name, checks, row):
        low, high = span
        mean, sd = (low + high) / 2, (high - low) / 6
        points = np.clip(stats.norm.ppf(_QUANTILE_LEVELS, loc=mean, scale=sd), low, high)
        return {
            "kind": "numeric",
            "quantiles": {"levels": list(_QUANTILE_LEVELS), "values": [float(v) for v in points]},
            "mean": mean,
            "sd": sd,
            "integer": low.is_integer() and high.is_integer(),
        }
    labels = _labels_of(name, checks, row)
    if len(labels) < 2:
        raise ValueError(
            f"column {name!r} has no range and fewer than two labels in the data checks or the "
            "dictionary, so no synthetic outcome can be drawn"
        )
    count = max(1, complete // len(labels))
    return {"kind": "categorical", "levels": [{"label": x, "count": count} for x in labels]}


def synthetic_outcomes(
    answer: Answer, outcomes: list[str], dictionary: list[dict], checks: list[dict]
) -> Answer:
    """``answer`` with each of ``outcomes`` that it does not release (absent, or numeric with its
    quantiles withheld) replaced by ``synthetic_column``; the names replaced are listed under
    ``synthetic``. The same inputs give the same answer, so a twin drawn from it with one seed is
    the same twin."""
    rows = {str(row["column"]): row for row in dictionary}
    columns = dict(answer["columns"])
    made = []
    for name in outcomes:
        found = columns.get(name)
        if found is not None and not (found["kind"] == "numeric" and found["quantiles"] is None):
            continue
        columns[name] = synthetic_column(name, checks, rows.get(name, {}), int(answer["complete"]))
        made.append(name)
    if not made:
        return answer
    return {**answer, "columns": columns, "synthetic": [*answer.get("synthetic", []), *made]}


# -- drawing ------------------------------------------------------------------------------------


def _margin(column: dict, min_cell: int) -> tuple | None:
    """A hashable description of a column whose margin has heavy ties (a category, or a number
    with few distinct values); None for a column that is continuous."""
    if column["kind"] == "categorical":
        _, weights = _released_levels(column, min_cell)
        return ("categorical", tuple(weights))
    quantiles = column["quantiles"]
    if len(set(quantiles["values"])) >= _FEW_DISTINCT:
        return None
    return (
        "numeric",
        tuple(quantiles["levels"]),
        tuple(quantiles["values"]),
        bool(column["integer"]),
    )


def _margin_codes(margin: tuple, u: np.ndarray) -> np.ndarray:
    """The codes a rank correlation sees for uniform draws ``u`` of a margin: the position of the
    level, or the number."""
    if margin[0] == "categorical":
        edges = np.cumsum(margin[1]) / sum(margin[1])
        return np.minimum(np.searchsorted(edges, u, side="right"), len(margin[1]) - 1).astype(float)
    values = np.interp(u, margin[1], margin[2])
    return np.rint(values) if margin[3] else values


@lru_cache(maxsize=4096)
def _calibrated(rho: float, first: tuple | None, second: tuple | None) -> float:
    """The latent normal correlation whose Spearman correlation, after the two margins are applied
    to a large draw (fixed seed), equals ``rho``. A margin with ties lowers the rank correlation
    of the same latent pair, so the continuous formula would leave the twin short of the release.
    A continuous margin (``None``) is applied as the identity on ranks."""
    rng = np.random.default_rng(_CALIBRATION_SEED)
    base = rng.standard_normal((2, _CALIBRATION_ROWS))

    def spearman(latent: float) -> float:
        second_z = latent * base[0] + math.sqrt(1 - latent**2) * base[1]
        codes = []
        for margin, z in ((first, base[0]), (second, second_z)):
            u = np.asarray(stats.norm.cdf(z))
            codes.append(u if margin is None else _margin_codes(margin, u))
        ranks = [stats.rankdata(c) for c in codes]
        if ranks[0].std() == 0 or ranks[1].std() == 0:
            return 0.0
        return float(np.corrcoef(ranks[0], ranks[1])[0, 1])

    low, high = -_LATENT_LIMIT, _LATENT_LIMIT
    if rho <= spearman(low):
        return low
    if rho >= spearman(high):
        return high
    for _ in range(_CALIBRATION_STEPS):
        middle = (low + high) / 2
        value = spearman(middle)
        if abs(value - rho) < _CALIBRATION_TOLERANCE:
            return middle
        low, high = (middle, high) if value < rho else (low, middle)
    return (low + high) / 2


#: Latent correlations by the released correlation, margins and floor they come from. A power
#: diagnosis draws many twins of one answer; the calibration search runs once for it.
_LATENT: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
_LATENT_KEPT = 64
_LATENT_LOCK = threading.Lock()


def _latent_correlation(answer: Answer, min_cell: int) -> np.ndarray:
    """``_latent_of`` for ``answer``, computed once per distinct released correlation, margins
    and floor; a copy, so a caller cannot change what the next draw reads."""
    names = list(answer["correlation"]["columns"])
    try:
        key = (
            json.dumps(
                [answer["correlation"], [answer["columns"][name] for name in names]],
                sort_keys=True,
                allow_nan=True,
            ),
            min_cell,
        )
    except TypeError:  # a value JSON cannot write: no memory, compute it
        return _latent_of(answer, min_cell)
    with _LATENT_LOCK:
        found = _LATENT.get(key)
        if found is not None:
            _LATENT.move_to_end(key)
            return found.copy()
    found = _latent_of(answer, min_cell)
    with _LATENT_LOCK:
        _LATENT[key] = found
        while len(_LATENT) > _LATENT_KEPT:
            _LATENT.popitem(last=False)
    return found.copy()


def _latent_of(answer: Answer, min_cell: int) -> np.ndarray:
    """The correlation of the latent normals that gives the released rank correlations: a missing
    entry is 0, the matrix is made symmetric, then repaired to the nearest positive definite one
    by eigenvalue clipping and rescaled to a unit diagonal.

    Two continuous columns use ``2 sin(pi rho / 6)``. A pair with a categorical column or a number
    with few distinct values is calibrated by search instead."""
    correlation = answer["correlation"]
    names = list(correlation["columns"])
    k = len(names)
    rho = np.array(
        [[0.0 if v is None else float(v) for v in row] for row in correlation["matrix"]]
    ).reshape(k, k)
    rho = (rho + rho.T) / 2
    latent = 2 * np.sin(np.pi * rho / 6)
    margins = [_margin(answer["columns"][name], min_cell) for name in names]
    for i in range(k):
        for j in range(i + 1, k):
            if rho[i, j] != 0 and (margins[i] is not None or margins[j] is not None):
                latent[i, j] = latent[j, i] = _calibrated(float(rho[i, j]), margins[i], margins[j])
    np.fill_diagonal(latent, 1.0)
    values, vectors = np.linalg.eigh(latent)
    repaired = (vectors * np.clip(values, _EIGENVALUE_FLOOR, None)) @ vectors.T
    scale = np.sqrt(np.diag(repaired))
    return repaired / np.outer(scale, scale)


def _uniforms(
    answer: Answer, n: int, rng: np.random.Generator, min_cell: int
) -> dict[str, np.ndarray]:
    """One uniform draw per column: the related columns through the copula, the others alone."""
    correlation = answer["correlation"]
    related = list(correlation["columns"])
    uniforms: dict[str, np.ndarray] = {}
    if related:
        chol = np.linalg.cholesky(_latent_correlation(answer, min_cell))
        latent = rng.standard_normal((n, len(related))) @ chol.T
        for i, name in enumerate(related):
            uniforms[name] = np.asarray(stats.norm.cdf(latent[:, i]))
    for name in answer["columns"]:
        if name not in uniforms:
            uniforms[name] = rng.random(n)
    return uniforms


def _numeric_values(column: dict, u: np.ndarray) -> np.ndarray:
    """The inverse CDF over the released quantiles; a draw below p1 or above p99 gets p1 or p99."""
    quantiles = column["quantiles"]
    values = np.interp(u, quantiles["levels"], quantiles["values"])
    return np.rint(values) if column["integer"] else values


def _numeric_text(values: np.ndarray, integer: bool) -> np.ndarray:
    if integer:
        return np.asarray(values, dtype=np.int64).astype(str).astype(object)
    return np.array([number_text(float(v)) for v in values], dtype=object)


def _categorical_labels(column: dict, min_cell: int, u: np.ndarray) -> np.ndarray:
    labels, weights = _released_levels(column, min_cell)
    edges = np.cumsum(weights) / sum(weights)
    picked = np.minimum(np.searchsorted(edges, u, side="right"), len(labels) - 1)
    return np.array(labels, dtype=object)[picked]


def draw_twin(answer: dict, card: DataCard, n: int, seed: int) -> pd.DataFrame:
    """``n`` rows with one text column per released column and no missing cell; the same
    ``seed`` gives the same rows. ``card`` is the card ``twin_card`` made from ``answer``."""
    names = [v.name for v in sorted(card.variables, key=lambda v: v.position)]
    if names != list(answer["columns"]):
        raise ValueError("the card and the release name different columns")
    uniforms = _uniforms(answer, n, np.random.default_rng(seed), card.min_cell)
    cells: dict[str, np.ndarray] = {}
    for name in names:
        column = answer["columns"][name]
        if column["kind"] == "numeric":
            values = _numeric_values(column, uniforms[name])
            cells[name] = _numeric_text(values, bool(column["integer"]))
        else:
            cells[name] = _categorical_labels(column, card.min_cell, uniforms[name])
    return pd.DataFrame(cells, index=pd.RangeIndex(n), dtype=object)


# -- fidelity -----------------------------------------------------------------------------------


def _total_variation(first: np.ndarray, second: np.ndarray) -> float:
    return float(0.5 * np.abs(first - second).sum())


def _categorical_distance(column: dict, cells: pd.Series) -> float:
    """The distance between the released shares and the twin's over the labels whose count is
    released; a hidden merged count leaves that group out of both."""
    labels = [str(level["label"]) for level in column["levels"]]
    counts = [float(level["count"]) for level in column["levels"]]
    merged = column.get("merged")
    if merged and merged["count"] is not None:
        labels.append(_merged_label(merged))
        counts.append(float(merged["count"]))
    seen = cells.value_counts()
    twin = np.array([float(seen.get(label, 0)) for label in labels])
    if sum(counts) == 0 or twin.sum() == 0:
        return 1.0
    return _total_variation(np.array(counts) / sum(counts), twin / twin.sum())


def _numeric_distance(column: dict, cells: pd.Series) -> float:
    """The distance over bins cut at the released deciles. The released share of a bin is the
    share of the released quantile function, which a plain 10 % would misstate for whole numbers."""
    quantiles = column["quantiles"]
    deciles = np.unique(np.array(quantiles["values"])[9:90:10])  # p10, p20, ..., p90
    grid = _numeric_values(column, (np.arange(_IDEAL_GRID) + 0.5) / _IDEAL_GRID)
    values = pd.to_numeric(cells).to_numpy(dtype=float)
    bins = len(deciles) + 1
    released = np.bincount(np.searchsorted(deciles, grid, side="right"), minlength=bins)
    twin = np.bincount(np.searchsorted(deciles, values, side="right"), minlength=bins)
    return _total_variation(released / released.sum(), twin / max(twin.sum(), 1))


def _coded(cells: pd.Series, column: dict) -> pd.Series:
    """A column as the correlation codes it: the number, or the position in the released level
    order with the merged group after the shown levels."""
    if column["kind"] == "numeric":
        return pd.to_numeric(cells).astype(float)
    shown = [str(level["label"]) for level in column["levels"]]
    position = {label: i for i, label in enumerate(shown)}
    return cells.map(lambda v: position.get(v, len(shown))).astype(float)


def fidelity(frame: pd.DataFrame, answer: dict) -> dict:
    """How far a twin is from the release it was drawn from.

    ``marginal_max_tv`` is the largest total-variation distance over the columns (categorical:
    level shares; numeric: shares of the bins between the released deciles).
    ``correlation_max_abs_diff`` is the largest absolute gap between the twin's Spearman
    correlation and the released one over the released pairs."""
    distances = [0.0]
    for name, column in answer["columns"].items():
        if column["kind"] == "numeric":
            distances.append(_numeric_distance(column, frame[name]))
        else:
            distances.append(_categorical_distance(column, frame[name]))
    correlation = answer["correlation"]
    related = list(correlation["columns"])
    ranks = {
        name: _coded(frame[name], answer["columns"][name]).rank(method="average").to_numpy()
        for name in related
    }
    gaps = [0.0]
    for i, first in enumerate(related):
        for j in range(i + 1, len(related)):
            released = correlation["matrix"][i][j]
            if released is None:
                released = correlation["matrix"][j][i]
            second = related[j]
            if released is None or ranks[first].std() == 0 or ranks[second].std() == 0:
                continue
            twin = float(np.corrcoef(ranks[first], ranks[second])[0, 1])
            if math.isfinite(twin):
                gaps.append(abs(twin - float(released)))
    return {
        "marginal_max_tv": round(max(distances), 6),
        "correlation_max_abs_diff": round(max(gaps), 6),
    }
