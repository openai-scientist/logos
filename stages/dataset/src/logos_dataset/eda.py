"""The picture story of a table: about ten charts in seven layers, each with its explanation in
three levels, built from the profile and the findings of the check suite.

The layers, in order:

- ``structure``: what the table holds (rows, columns, the kind of each column, the unit);
- ``columns``: one column at a time, the chart its kind calls for;
- ``quality``: empty cells, words and codes that stand for a missing value;
- ``relations``: how the columns other than the outcome move together;
- ``outcome``: how each column relates to the outcome, behind the gate;
- ``multivariate``: the shape of all numeric columns together (principal components, clusters);
- ``time_and_groups``: change along the rows or the time, and units measured several times.

Which column charts are shown follows the findings that name each column; the others go to
``more``. Every chart but those of the outcome reads the columns other than the outcome on every
row, and never the outcome.

A chart of the outcome opens only through the seal's gate: there is a seal decision, and the
read is a ``Look`` based on it and on what was predicted (a ``Prediction``, which says when none
was stated: nobody is asked for one). The chart then shows each column's relation with the outcome
against the noise bar of shuffles and is labelled exploratory, not tested. A lineup hides the real
chart among copies drawn with the outcome shuffled; the pick of the researcher is recorded."""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from logos_data import leads
from logos_data.objects import (
    Finding,
    Lineup,
    LineupChoice,
    Look,
    Prediction,
    RaisedQuestion,
    digest,
)
from logos_data.params import Params
from logos_data.record import StudyRecord
from logos_data.units import whole_units
from logos_dataset import charts, explain
from logos_dataset.explain import Explanation, count, names, p_text, share
from logos_dataset.profile import Profile, View
from logos_dataset.seal import UNSEALED, NotSealed, SealGate, group_codes
from logos_dataset.steps import cell_key
from logos_dataset.suite import _outcome_values

LAYERS = (
    "structure",
    "columns",
    "quality",
    "relations",
    "outcome",
    "multivariate",
    "time_and_groups",
)
#: The defaults of ``Params``, named for readers of the story; the code reads ``p``.
SMALL_CELL: int = Params.model_fields["min_cell"].default
LINEUP_PANELS: int = Params.model_fields["lineup_panels"].default
EXPLORATORY = "exploratory, not tested"
AFTER_LOOKING = "generated after looking"
NO_PREDICTION = "no prediction stated before looking"
OUTCOME_LOOK = "eda_outcome_relation"  # the check of the look that opens the chart of the outcome
OTHER = "other"
EMPTY = "(empty)"


log = logging.getLogger(__name__)


class LineupError(ValueError):
    """The lineup is unknown or was already answered."""


@dataclass
class Item:
    layer: str
    kind: str
    title: str
    columns: list[str]
    spec: dict[str, Any] | None
    explanation: Explanation
    n: int
    part: str
    based_on: list[str] = field(default_factory=list)
    gated: bool = False
    held_back: list[str] = field(default_factory=list)  # the honesty rules its spec broke

    def as_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "kind": self.kind,
            "title": self.title,
            "columns": self.columns,
            "spec": self.spec,
            "explanation": self.explanation.as_dict(),
            "n": self.n,
            "part": self.part,
            "based_on": self.based_on,
            "gated": self.gated,
            "held_back": self.held_back,
        }


@dataclass
class Story:
    items: list[Item]
    more: list[Item]
    layers: list[dict[str, str]]

    @property
    def charts(self) -> list[Item]:
        return [i for i in self.items if i.spec is not None]

    def as_dict(self) -> dict[str, Any]:
        return {
            "vega_lite": charts.SCHEMA_URL,
            "layers": self.layers,
            "items": [i.as_dict() for i in self.items],
            "more": [i.as_dict() for i in self.more],
        }


# ---- reading the columns ------------------------------------------------------------------------


def _numbers(view: View, column: str) -> np.ndarray:
    return view.typed[column].dropna().to_numpy(dtype=float)


def _labels(view: View, column: str) -> pd.Series:
    """Each cell as the text of its level, an empty cell as ``(empty)``."""
    cells = view.typed[column]
    if pd.api.types.is_numeric_dtype(cells):
        text = cells.map(lambda v: None if pd.isna(v) else f"{float(v):g}")
    else:
        text = cells.astype("string")
    return text.astype(object).where(text.notna(), EMPTY)


def _tally(labels: pd.Series, p: Params | None = None) -> tuple[list[tuple[str, int]], int]:
    """Levels by frequency, those of fewer than ``p.min_cell`` rows and the rarer ones beyond
    ``p.max_bars`` merged into ``other``; and how many levels were merged."""
    p = p or Params()
    counts = labels.value_counts()
    levels = [(str(k), int(v)) for k, v in counts.items()]
    common = [x for x in levels if x[1] >= p.min_cell]
    if len(common) == len(levels) and len(levels) <= p.max_bars:
        return levels, 0
    kept = common[: p.max_bars - 1]
    rest = len(levels) - len(kept)
    return [*kept, (OTHER, sum(v for _, v in levels) - sum(v for _, v in kept))], rest


def _merged(groups: list[dict[str, Any]], p: Params | None = None) -> list[dict[str, Any]]:
    """Adjacent bins merged until none holds 1 to ``p.min_cell - 1`` rows: a bin that small
    would tell of those rows, and the publishing rule blanks it, so the chart would be dropped.
    Each bin has ``start``, ``end`` and ``count``; a merged one spans them (the tails merge
    inward), so the chart stays and its shape is kept where the rows are."""
    p = p or Params()
    out: list[dict[str, Any]] = []
    for g in groups:
        if out and 0 < out[-1]["count"] < p.min_cell:
            out[-1] = {**out[-1], "end": g["end"], "count": out[-1]["count"] + g["count"]}
        else:
            out.append(dict(g))
    while len(out) > 1 and 0 < out[-1]["count"] < p.min_cell:
        last = out.pop()
        out[-1] = {**out[-1], "end": last["end"], "count": out[-1]["count"] + last["count"]}
    return out


def _too_few(hidden: int, what: str, p: Params | None = None) -> list[str]:
    """The note on the groups or cells of fewer than ``p.min_cell`` rows left out of a chart:
    their statistics would tell of those few rows."""
    p = p or Params()
    if not hidden:
        return []
    plural = "" if hidden == 1 else "s"
    return [f"{hidden} {what}{plural} with too few rows (under {p.min_cell}) not drawn"]


def _box(x: np.ndarray) -> tuple[dict[str, float], int]:
    q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo = x[x >= q1 - 1.5 * iqr].min()
    hi = x[x <= q3 + 1.5 * iqr].max()
    beyond = int(((x < lo) | (x > hi)).sum())
    return {"lo": lo, "q1": q1, "median": median, "q3": q3, "hi": hi}, beyond


def _skew(x: np.ndarray) -> float:
    sd = x.std()
    return float(((x - x.mean()) ** 3).mean() / sd**3) if sd > 0 else 0.0


def _edges(x: np.ndarray, log: bool, p: Params | None = None) -> np.ndarray:
    """Bin edges of numpy's Freedman-Diaconis width (``histogram_bin_edges(bins="fd")``), Sturges'
    when the quartiles are equal; between ``p.hist_min_bins`` and ``p.hist_max_bins`` bins, the
    most a chart draws."""
    p = p or Params()
    v = np.log10(x) if log else x
    lo, hi = float(v.min()), float(v.max())
    if hi == lo:
        return np.array([lo - 0.5, hi + 0.5]) if not log else 10 ** np.array([lo - 0.5, hi + 0.5])
    q1, q3 = np.quantile(v, [0.25, 0.75])
    if q3 > q1 and (hi - lo) * len(v) ** (1 / 3) > 2 * (q3 - q1) * p.hist_max_bins:
        # past the cap: numpy would lay every Freedman-Diaconis bin out first
        bins = p.hist_max_bins
    else:
        bins = len(np.histogram_bin_edges(v, bins="fd" if q3 > q1 else "sturges")) - 1
    edges = np.linspace(lo, hi, min(max(bins, p.hist_min_bins), p.hist_max_bins) + 1)
    return 10**edges if log else edges


def _uses_log(x: np.ndarray) -> bool:
    return bool(len(x) > 0 and x.min() > 0 and x.max() / x.min() >= 100 and _skew(x) > 2)


# ---- the findings -------------------------------------------------------------------------------


def _hits(findings: list[Finding], outcome: bool = False) -> list[Finding]:
    """The findings that found something; those that read the outcome only with ``outcome``, so
    no chart before the gate tells anything of the outcome."""
    return [
        f
        for f in findings
        if f.kind not in ("clear", "skipped") and (outcome or not f.reads_outcome)
    ]


def _hits_on(findings: list[Finding], column: str) -> list[Finding]:
    return [f for f in _hits(findings) if f.columns and f.columns[0] == column]


def _score(findings: list[Finding], column: str, p: Params | None = None) -> int:
    p = p or Params()
    score = 0
    for f in _hits_on(findings, column):
        score += dict(p.chart_weights).get(f.kind, 0)
    return score


def _why(found: list[Finding], default: str) -> str:
    if not found:
        return default
    return " ".join(explain.finding(f).why for f in found[:2])


def _seen(found: list[Finding]) -> str:
    return " ".join(explain.finding(f).see for f in found[:2])


def _detail(method: str, found: list[Finding]) -> str:
    ids = ", ".join(f.id for f in found)
    tail = f" Findings: {ids}." if ids else ""
    return f"{method} Read on every row; the outcome is not read.{tail}"


def _item(
    layer: str,
    kind: str,
    title: str,
    columns: list[str],
    spec: dict[str, Any],
    n: int,
    see: str,
    why: str,
    method: str,
    found: list[Finding] | None = None,
) -> Item:
    """A chart read on every row, based on the findings it tells of."""
    found = found or []
    explanation = Explanation(see, why, _detail(method, found))
    return Item(
        layer, kind, title, list(columns), spec, explanation, n, "all", [f.id for f in found]
    )


# ---- the layers before the outcome --------------------------------------------------------------


def _structure(profile: Profile, findings: list[Finding]) -> Item:
    view = profile.view
    roles = Counter(view.roles[c] for c in view.features)
    # a tally of columns, not of rows: its own key, so the rule on small counts of rows passes it
    records = [{"label": r, "value": k} for r, k in roles.most_common()]
    rows, width = view.raw.shape
    notes = [f"outcome set aside: {view.outcome}"] if view.outcome else []
    units = [
        f
        for f in _hits(findings)
        if f.kind == "repeated_configuration"
        or (f.kind == "unit_candidate" and f.columns[0] in profile.units)
    ]
    keys = [f.columns[0] for f in _hits(findings) if f.kind == "key_candidate"]
    title = f"What the table holds: {rows:,} rows, {width} columns"
    spec = charts.bars(
        title,
        records,
        n=rows,
        part="all",
        layer="structure",
        label_title="kind of column",
        value_title="columns",
        value="value",
        notes=notes,
    )
    kinds = ", ".join(f"{k} {r}" for r, k in roles.most_common())
    unit = (
        explain.finding(units[0]).see
        if units
        else "No column repeats a unit over several rows: each row reads as one case."
    )
    see = f"The table has {rows:,} rows and {width} columns: {kinds}. {unit}"
    why = (
        "The kind of each column decides which chart and which test fit it, and the unit decides "
        "what one row stands for: a column read as the wrong kind gives wrong summaries."
    )
    method = (
        "Kinds are suggested from the values alone (the data core profile, before the seal)."
        + (f" Key candidates: {names(keys)}." if keys else "")
    )
    return _item(
        "structure", "bars", title, list(view.features), spec, rows, see, why, method, units
    )


def _numeric_item(
    view: View, column: str, findings: list[Finding], p: Params | None = None
) -> Item | None:
    p = p or Params()
    x = _numbers(view, column)
    if len(x) == 0:
        return None
    found = _hits_on(findings, column)
    n = len(view.raw)
    empty = n - len(x)
    notes = [f"{empty:,} empty cells left out"] if empty else []
    distinct = np.unique(x)
    if len(distinct) <= p.value_bars:
        values, counts = np.unique(x, return_counts=True)
        spans = _merged(
            [{"start": v, "end": v, "count": int(c)} for v, c in zip(values, counts, strict=True)],
            p,
        )
        records = [
            {
                "label": f"{g['start']:g}" if g["start"] == g["end"]
                else f"{g['start']:g}–{g['end']:g}",
                "count": g["count"],
            }
            for g in spans
            if g["count"] == 0 or g["count"] >= p.min_cell
        ]  # fmt: skip
        title = f"{column}: rows at each value"
        spec = charts.bars(
            title, records, n=n, part="all", layer="columns", label_title=column, notes=notes
        )
        top = int(np.argmax(counts))
        see = (
            f"{column} takes {len(values)} values; the most common, {values[top]:g}, holds "
            f"{share(counts[top] / len(x))} of its {len(x):,} filled rows."
        )
        if found:
            see += " " + _seen(found)
        why = _why(
            found,
            "A column of few values is read as counts or levels, not as a smooth "
            "measure: each bar is one value.",
        )
        method = "One bar per distinct value, each as long as its rows."
        return _item("columns", "value_bars", title, [column], spec, n, see, why, method, found)
    log = _uses_log(x)
    edges = _edges(x, log, p)
    hist = np.histogram(x, edges)[0]
    bins = _merged(
        [
            {"start": float(a), "end": float(b), "count": int(c)}
            for a, b, c in zip(edges[:-1], edges[1:], hist, strict=True)
        ],
        p,
    )
    bins = [b for b in bins if b["count"] == 0 or b["count"] >= p.min_cell]
    box, beyond = _box(x)
    zeros = int((x == 0).sum())
    if zeros and not log:
        notes.append(f"{zeros:,} rows are exactly 0")
    title = f"{column}: how its values spread"
    spec = charts.histogram(
        title, column, bins, box, n=n, part="all", layer="columns", log=log, notes=notes
    )
    see = (
        f"Half of the {len(x):,} values of {column} lie between {box['q1']:.4g} and "
        f"{box['q3']:.4g}, around a median of {box['median']:.4g}; the smallest is "
        f"{x.min():.4g}, the largest {x.max():.4g}, and {beyond:,} lie beyond the whiskers."
    )
    if found:
        see += " " + _seen(found)
    why = _why(
        found,
        "The shape of a column (one peak or several, a long tail, a spike) decides "
        "which summary and which model describe it fairly.",
    )
    method = (
        f"Histogram of {len(bins)} bins of the Freedman-Diaconis width "
        f"({p.hist_min_bins} to {p.hist_max_bins} bins)"
        + (", on a log scale since the values span more than two powers of ten" if log else "")
        + "; box from the quartiles, whiskers at the farthest values within 1.5 interquartile "
        "ranges."
    )
    return _item("columns", "histogram", title, [column], spec, n, see, why, method, found)


def _level_item(view: View, column: str, findings: list[Finding], p: Params | None = None) -> Item:
    p = p or Params()
    labels = _labels(view, column)
    levels, merged = _tally(labels, p)
    # a bar of fewer than ``p.min_cell`` rows would tell of those rows: counted, not drawn
    hidden = sum(1 for _, v in levels if v < p.min_cell)
    levels = [(k, v) for k, v in levels if v >= p.min_cell] or levels
    notes = _too_few(hidden, "level", p) if hidden and len(levels) else []
    found = _hits_on(findings, column)
    n = len(view.raw)
    binary = view.roles[column] == "binary"
    if binary:
        records = [{"label": k, "share": v / n, "count": v} for k, v in levels]
        title = f"{column}: share of each value"
        spec = charts.bars(
            title,
            records,
            n=n,
            part="all",
            layer="columns",
            label_title=column,
            value="share",
            value_title="share of rows",
            fmt=".0%",
            notes=notes,
        )
    else:
        records = [{"label": k, "count": v} for k, v in levels]
        title = f"{column}: rows at each level"
        spec = charts.bars(
            title,
            records,
            n=n,
            part="all",
            layer="columns",
            label_title=column,
            merged=merged,
            notes=notes,
        )
    top, top_n = levels[0]
    see = (
        f"{column} has {labels.nunique()} levels; the most common, “{top}”, holds "
        f"{share(top_n / n)} of the rows."
    )
    if merged:
        see += f" The {merged} rarest levels are drawn as one bar, “{OTHER}”."
    if found:
        see += " " + _seen(found)
    why = _why(
        found,
        "Levels with few rows give unstable comparisons, and a level that "
        "dominates leaves little to compare.",
    )
    method = "Bars sorted by rows; " + (
        "shares of all rows."
        if binary
        else f"at most {p.max_bars} bars, the rarer levels merged into “{OTHER}”."
    )
    return _item(
        "columns",
        "shares" if binary else "level_bars",
        title,
        [column],
        spec,
        n,
        see,
        why,
        method,
        found,
    )


def column_item(
    view: View, column: str, findings: list[Finding], p: Params | None = None
) -> Item | None:
    """The chart of one column, by its kind; None for a kind that has no chart of its own (a key,
    free text, a constant, a time)."""
    p = p or Params()
    role = view.roles[column]
    if role in ("continuous", "discrete"):
        return _numeric_item(view, column, findings, p)
    if role in ("categorical", "binary"):
        return _level_item(view, column, findings, p)
    return None


def _quality(view: View, findings: list[Finding]) -> Item:
    n = len(view.raw)
    words = {
        f.columns[0]: sum(f.counts.get("levels", {}).values())
        for f in _hits(findings)
        if f.kind == "missing_word"
    }
    codes: Counter[str] = Counter()
    for f in _hits(findings):
        if f.kind == "end_code":
            codes[f.columns[0]] += int(f.counts.get("n_rows") or 0)
    rows: list[tuple[str, str, int]] = []
    for column in view.features:
        empty = int(view.typed[column].isna().sum())
        for kind, value in (
            ("empty", empty),
            ("word for a missing value", words.get(column, 0)),
            ("code at an end", codes.get(column, 0)),
        ):
            if value:
                rows.append((column, kind, value))
    totals = Counter()
    for column, _, value in rows:
        totals[column] += value
    order = sorted(totals, key=lambda c: (-totals[c], view.features.index(c)))
    records = [{"label": c, "kind": k, "count": v} for c in order for col, k, v in rows if col == c]
    duplicates = next((f for f in _hits(findings) if f.kind == "exact_duplicates"), None)
    notes = []
    if duplicates:
        notes.append(f"{count(duplicates.counts.get('n_duplicates'))} rows repeat an earlier row")
    if not records:
        records = [{"label": c, "kind": "empty", "count": 0} for c in view.features]
        notes.append("no empty cell, no word or code for a missing value")
    title = "Cells to look at before any analysis"
    spec = charts.bars(
        title,
        records,
        n=n,
        part="all",
        layer="quality",
        label_title="column",
        color="kind",
        notes=notes,
    )
    looked = ("missing_word", "end_code", "exact_duplicates")
    found = [f for f in _hits(findings) if f.kind in looked]
    if totals:
        worst = order[0]
        see = (
            f"{len(totals)} of {len(view.features)} columns hold cells to look at; {worst} holds "
            f"the most ({totals[worst]:,} of {n:,} rows)."
        )
    else:
        see = f"None of the {len(view.features)} columns holds an empty cell, a word or a code for"
        see += " a missing value."
    if duplicates:
        see += " " + explain.finding(duplicates).see
    why = (
        "An empty cell was not measured. A word such as “unknown” or a code such as 999 may be "
        "a value not measured or a real answer: read the wrong way it biases every summary, so "
        "each needs a decision from a document or a person first."
    )
    method = (
        "Per column: empty cells (declared missing codes included), words for a missing value and "
        "codes at an end of the range, from the check suite."
    )
    return _item("quality", "stacked_bars", title, list(order), spec, n, see, why, method, found)


def _codes(labels: pd.Series) -> tuple[np.ndarray, int]:
    codes, levels = pd.factorize(labels, sort=True)
    return codes, len(levels)


def _cramers_v(a: np.ndarray, ka: int, b: np.ndarray, kb: int) -> float:
    """Cramér's V with Bergsma's bias correction (2013)."""
    n = len(a)
    table = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    expected = np.outer(rows, cols) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = float(np.where(expected > 0, (table - expected) ** 2 / expected, 0.0).sum())
    r, k = (rows > 0).sum(), (cols > 0).sum()
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denominator = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2 / denominator)) if denominator > 0 else 0.0


def _correlation_ratio(codes: np.ndarray, k: int, x: np.ndarray) -> float:
    """The correlation ratio of ``x`` across the groups ``codes``."""
    held = ~np.isnan(x)
    codes, x = codes[held], x[held]
    if len(x) < 2:
        return 0.0
    sizes = np.bincount(codes, minlength=k)
    sums = np.bincount(codes, weights=x, minlength=k)
    mean = x.mean()
    present = sizes > 0
    between = float((sizes[present] * (sums[present] / sizes[present] - mean) ** 2).sum())
    total = float(((x - mean) ** 2).sum())
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def _ranked(
    view: View, findings: list[Finding], columns: list[str], p: Params | None = None
) -> list[str]:
    p = p or Params()
    return sorted(columns, key=lambda c: (-_score(findings, c, p), view.features.index(c)))


def _relations(view: View, findings: list[Finding], p: Params | None = None) -> list[Item]:
    p = p or Params()
    n = len(view.raw)
    numeric = [c for c in view.numeric if np.nanstd(view.typed[c].to_numpy(float)) > 0]
    of = len(numeric)
    numeric = _ranked(view, findings, numeric, p)[: p.max_pairs_columns]
    categorical = [c for c in view.categorical if view.typed[c].nunique() <= p.max_levels]
    levels_of = len(categorical)
    categorical = _ranked(view, findings, categorical, p)[: p.max_pairs_columns]
    items: list[Item] = []
    pairs: list[tuple[float, str, str, str]] = []
    if len(numeric) >= 2:
        rho = view.typed[numeric].rank().corr()
        cells = [
            {"a": a, "b": b, "value": float(rho.loc[a, b]) if pd.notna(rho.loc[a, b]) else None}
            for a in numeric
            for b in numeric
        ]
        upper = [
            (abs(float(rho.loc[a, b])), a, b)
            for i, a in enumerate(numeric)
            for b in numeric[i + 1 :]
            if pd.notna(rho.loc[a, b])
        ]
        strong = sorted(upper, reverse=True)
        pairs += [(v, a, b, "numbers") for v, a, b in strong[:1]]
        title = "How the numeric columns move together"
        spec = charts.matrix(
            title, cells, value_title="Spearman correlation", n=n, part="all", layer="relations"
        )
        top = strong[0] if strong else (0.0, "", "")
        close = sum(1 for v, _, _ in upper if v >= 0.8)
        see = (
            f"Of {len(upper)} pairs of numeric columns, {close} move almost together "
            f"(|correlation| at least 0.8); the closest pair is {top[1]} and {top[2]} "
            f"({float(rho.loc[top[1], top[2]]):.2f})."
            if strong
            else "No pair could be compared."
        )
        see += _left_out(len(numeric), of, "numeric")
        found = [f for f in _hits(findings) if f.kind == "linear_combination"]
        if found:
            see += " " + _seen(found)
        why = _why(
            found,
            "Columns that move together carry the same information twice: a model "
            "that uses both cannot tell their effects apart.",
        )
        method = (
            "Spearman rank correlation of each pair of numeric columns, on the rows where both are "
            "filled; the columns with findings first."
        )
        items.append(_item("relations", "matrix", title, numeric, spec, n, see, why, method, found))
    coded = {c: _codes(_labels(view, c)) for c in categorical}
    for i, a in enumerate(categorical):
        for b in categorical[i + 1 :]:
            pairs.append((_cramers_v(*coded[a], *coded[b]), a, b, "levels"))
        for b in numeric:
            pairs.append(
                (_correlation_ratio(*coded[a], view.typed[b].to_numpy(float)), a, b, "groups")
            )
    if pairs:
        strength, a, b, kind = max(pairs, key=lambda t: t[0])
        item = _pair_item(view, a, b, kind, strength, p)
        see = item.explanation.see + _left_out(len(categorical), levels_of, "categorical")
        item.explanation = replace(item.explanation, see=see)
        items.append(item)
    return items


def _left_out(read: int, of: int, kind: str) -> str:
    """What a chart of the first ``read`` of ``of`` columns says of the others."""
    return "" if read == of else f" Read on {read} of the {of} {kind} columns."


def _pair_item(
    view: View, a: str, b: str, kind: str, strength: float, p: Params | None = None
) -> Item:
    p = p or Params()
    n = len(view.raw)
    if kind == "numbers":
        x, y = view.typed[a].to_numpy(float), view.typed[b].to_numpy(float)
        held = ~np.isnan(x) & ~np.isnan(y)
        x, y = x[held], y[held]
        xe = np.linspace(x.min(), x.max(), p.chart_grid + 1)
        ye = np.linspace(y.min(), y.max(), p.chart_grid + 1)
        grid = np.histogram2d(x, y, [xe, ye])[0]
        cells = [
            {"x0": xe[i], "x1": xe[i + 1], "y0": ye[j], "y1": ye[j + 1], "count": int(grid[i, j])}
            for i in range(p.chart_grid)
            for j in range(p.chart_grid)
            if grid[i, j] >= p.min_cell
        ]
        title = f"{a} against {b}"
        left_out = n - int(held.sum())
        notes = [f"{left_out:,} rows with an empty cell left out"] if left_out else []
        notes += _too_few(int(((grid > 0) & (grid < p.min_cell)).sum()), "cell", p)
        spec = charts.count_grid(
            title,
            cells,
            x_title=a,
            y_title=b,
            n=int(held.sum()),
            part="all",
            layer="relations",
            notes=notes,
        )
        see = (
            f"{a} and {b} rise or fall together (Spearman correlation of magnitude "
            f"{strength:.2f}), drawn as a grid of {p.chart_grid}×{p.chart_grid} cells shaded by "
            "their rows."
        )
        method = (
            f"A {p.chart_grid}×{p.chart_grid} grid over each column's range; no single point is "
            "drawn."
        )
        why = (
            "Two columns this close tell nearly the same thing; before reading either as a cause, "
            "ask whether one is computed from the other or both from a third."
        )
        return _item(
            "relations", "count_grid", title, [a, b], spec, int(held.sum()), see, why, method
        )
    labels = _labels(view, a)
    levels, merged = _tally(labels, p)
    kept = {k for k, _ in levels if k != OTHER}
    grouped = labels.where(labels.isin(kept), OTHER)
    order = [k for k, _ in levels]
    if kind == "groups":
        values = view.typed[b].to_numpy(float)
        records = []
        hidden = 0
        for level in order:
            x = values[(grouped == level).to_numpy() & ~np.isnan(values)]
            if len(x) >= p.min_cell:
                box, _ = _box(x)
                records.append({"group": level, **box, "count": len(x)})
            elif len(x):
                hidden += 1
        title = f"{b} across the levels of {a}"
        spec = charts.group_boxes(
            title,
            records,
            value_title=b,
            group_title=a,
            n=n,
            part="all",
            layer="relations",
            merged=merged,
            notes=_too_few(hidden, "group", p),
        )
        see = (
            f"The levels of {a} differ in {b} (correlation ratio {strength:.2f}): the medians run "
            f"from {min(r['median'] for r in records):.4g} to "
            f"{max(r['median'] for r in records):.4g}."
        )
        method = "One box per level: quartiles, whiskers at 1.5 interquartile ranges."
    else:
        other = _labels(view, b)
        other_levels, other_merged = _tally(other, p)
        other_kept = {k for k, _ in other_levels if k != OTHER}
        other = other.where(other.isin(other_kept), OTHER)
        table = pd.crosstab(grouped, other)
        records = []
        hidden = int(((table > 0) & (table < p.min_cell)).to_numpy().sum())
        for level in order:
            if level not in table.index:
                continue
            row = table.loc[level]
            row = row[row >= p.min_cell]  # a cell of fewer rows would tell of those rows
            total = int(row.sum())
            for value, c in row.items():
                records.append(
                    {"group": level, "level": str(value), "share": c / total, "count": int(c)}
                )
        merged = max(merged, other_merged)
        title = f"{b} within each level of {a}"
        spec = charts.stacked_shares(
            title,
            records,
            group_title=a,
            level_title=b,
            n=n,
            part="all",
            layer="relations",
            merged=merged,
            notes=_too_few(hidden, "cell", p),
        )
        see = (
            f"The mix of {b} changes across the levels of {a} (Cramér's V {strength:.2f}, "
            "corrected for bias): each bar is one level of "
            f"{a}, split into the shares of {b}."
        )
        method = "Shares within each level; Cramér's V with Bergsma's bias correction (2013)."
    why = (
        "Two columns tied this closely may record the same thing twice, or one may be filled "
        "from the other: read them together before using either."
    )
    return _item(
        "relations",
        "group_boxes" if kind == "groups" else "stacked_shares",
        title,
        [a, b],
        spec,
        n,
        see,
        why,
        method,
    )


def _hopkins(z: np.ndarray, rows: int, seed: int = 0) -> float:
    """Hopkins' statistic (Hopkins and Skellam 1954): near 0.5 for points spread at random, near
    1 for points in clusters. Read on at most ``rows`` rows, with a fixed seed."""
    rng = np.random.default_rng(seed)
    sample = z[rng.permutation(len(z))[:rows]]
    m = max(10, len(sample) // 10)
    uniform = rng.uniform(sample.min(axis=0), sample.max(axis=0), (m, sample.shape[1]))
    picked = sample[rng.choice(len(sample), m, replace=False)]

    def nearest(points: np.ndarray, skip_self: bool) -> np.ndarray:
        d = np.sqrt(((points[:, None, :] - sample[None, :, :]) ** 2).sum(axis=2))
        d.sort(axis=1)
        return d[:, 1] if skip_self else d[:, 0]

    u, w = nearest(uniform, False).sum(), nearest(picked, True).sum()
    return float(u / (u + w)) if u + w > 0 else 0.5


def _multivariate(view: View, findings: list[Finding], p: Params | None = None) -> list[Item]:
    p = p or Params()
    numeric = [c for c in view.numeric if np.nanstd(view.typed[c].to_numpy(float)) > 0]
    of = len(numeric)
    numeric = _ranked(view, findings, numeric, p)[: p.max_pairs_columns]
    if len(numeric) < 3:
        return []
    frame = view.typed[numeric].dropna()
    if len(frame) < 10:
        return []
    z = ((frame - frame.mean()) / frame.std(ddof=0)).to_numpy()
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    shares = s**2 / (s**2).sum()
    cumulative = np.cumsum(shares)
    for_80 = int(np.searchsorted(cumulative, 0.8) + 1)
    n = len(frame)
    notes = [f"{len(view.raw) - n:,} rows with an empty cell left out"] if n < len(view.raw) else []
    shown = min(len(shares), 10)
    records = [
        {"component": i + 1, "share": float(shares[i]), "cumulative": float(cumulative[i])}
        for i in range(shown)
    ]
    title = "How many directions the numeric columns need"
    spec = charts.scree(title, records, n=n, part="all", layer="multivariate", notes=notes)
    see = (
        f"{for_80} of {len(numeric)} directions hold 80% of the spread of the numeric columns; the "
        f"first holds {share(shares[0])}."
    ) + _left_out(len(numeric), of, "numeric")
    why = (
        "Few directions mean the columns repeat each other: the table holds less independent "
        "information than its width suggests."
    )
    method = (
        f"Principal components of the {len(numeric)} numeric columns, each centred and scaled to "
        "unit spread, on the rows where all are filled."
    )
    items = [_item("multivariate", "scree", title, numeric, spec, n, see, why, method)]
    scores = z @ vt[:2].T
    hopkins = _hopkins(z, p.hopkins_rows)
    pc1, pc2 = scores[:, 0], scores[:, 1]
    xe = np.linspace(pc1.min(), pc1.max(), p.chart_grid + 1)
    ye = np.linspace(pc2.min(), pc2.max(), p.chart_grid + 1)
    grid = np.histogram2d(pc1, pc2, [xe, ye])[0]
    cells = [
        {"x0": xe[i], "x1": xe[i + 1], "y0": ye[j], "y1": ye[j + 1], "count": int(grid[i, j])}
        for i in range(p.chart_grid)
        for j in range(p.chart_grid)
        if grid[i, j] >= p.min_cell
    ]
    notes = [*notes, *_too_few(int(((grid > 0) & (grid < p.min_cell)).sum()), "cell", p)]
    title = "The rows on the first two directions"
    spec = charts.count_grid(
        title,
        cells,
        x_title="first component",
        y_title="second component",
        n=n,
        part="all",
        layer="multivariate",
        notes=[*notes, f"Hopkins statistic {hopkins:.2f}"],
    )
    clustered = "in clusters" if hopkins >= 0.75 else "spread without clear clusters"
    loads = sorted(zip(np.abs(vt[0]), numeric, strict=True), reverse=True)[:3]
    see = (
        f"On the first two directions ({share(shares[0] + shares[1])} of the spread) the rows lie "
        f"{clustered} (Hopkins statistic {hopkins:.2f}; 0.5 is random, 1 fully clustered). The "
        f"first direction is mostly {names([c for _, c in loads])}."
    )
    why = (
        "Clusters of rows may be kinds of case that a single model mixes; an isolated cell may be "
        "rows unlike all others."
    )
    method = (
        f"Scores on the first two components as a {p.chart_grid}×{p.chart_grid} grid of counts; "
        "Hopkins' statistic "
        f"(Hopkins and Skellam 1954) on at most {p.hopkins_rows:,} rows with seed 0."
    )
    items.append(_item("multivariate", "count_grid", title, numeric, spec, n, see, why, method))
    return items


def _order(view: View) -> tuple[np.ndarray, str]:
    dates = view.of("datetime")
    if dates:
        times = view.dates(dates[0])
        if times.notna().all():
            return np.argsort(times.to_numpy(), kind="stable"), f"ordered by {dates[0]}"
    return np.arange(len(view.raw)), "in file order"


def _time_and_groups(
    view: View, findings: list[Finding], profile: Profile, p: Params | None = None
) -> list[Item]:
    p = p or Params()
    n = len(view.raw)
    items: list[Item] = []
    order, how = _order(view)
    blocks = np.array_split(order, p.order_blocks)
    along: dict[str, list[dict[str, Any]]] = {}
    for column in view.numeric if n >= p.order_blocks * p.min_cell else []:
        values = view.typed[column].to_numpy(float)
        if not np.nanstd(values) > 0:
            continue
        mean, sd = np.nanmean(values), np.nanstd(values)
        along[column] = [
            {"series": column, "x": i + 1, "y": (np.nanmean(values[block]) - mean) / sd}
            for i, block in enumerate(blocks)
            if np.isfinite(values[block]).any()
        ]
    if along:
        moves = {c: max(r["y"] for r in rows) - min(r["y"] for r in rows)
                 for c, rows in along.items()}  # fmt: skip
        drawn = sorted(moves, key=lambda c: -moves[c])[: p.drawn_series]
        records = [r for c in drawn for r in along[c]]
        title = f"How the columns change along the rows ({how})"
        spec = charts.lines(
            title,
            records,
            x_title=f"block of rows, {how} ({p.order_blocks} blocks)",
            y_title="block mean, in standard deviations from the column mean",
            n=n,
            part="all",
            layer="time_and_groups",
        )
        see = (
            f"The {len(drawn)} of {len(along)} numeric columns whose block means move most; "
            f"{drawn[0]} moves most, by {moves[drawn[0]]:.2f} of its standard deviations."
        )
        why = (
            "A change along the rows may be time, a sort of the file or chance: only the sources "
            "say which, and a split by row order puts unlike rows on each side when it is large."
        )
        method = f"Mean of each block of rows, {how}, minus the column mean, over its spread."
        items.append(
            _item(
                "time_and_groups",
                "lines",
                title,
                drawn,
                spec,
                n,
                see,
                why,
                method,
            )
        )
    repeated = next((f for f in _hits(findings) if f.kind == "repeated_configuration"), None)
    unit = next(
        (
            f
            for f in _hits(findings)
            if f.kind == "unit_candidate" and f.columns[0] in profile.units
        ),
        None,
    )
    group = unit or repeated
    if group is not None:
        columns = list(group.columns)
        if group is not unit:
            columns = list(group.statistics["configuration_columns"])
        sizes = np.bincount(group_codes(view.typed, columns))
        tally = Counter(int(s) for s in sizes if s > 0)
        what = "unit" if group is unit else "configuration"
        records = [{"label": f"{k} rows", "count": v} for k, v in sorted(tally.items())]
        title = f"Rows per {what}"
        spec = charts.bars(
            title,
            records,
            n=n,
            part="all",
            layer="time_and_groups",
            label_title=f"rows of one {what}",
            value_title=f"{what}s",
        )
        repeated_rows = int(sizes[sizes > 1].sum())
        see = (
            f"{len(sizes):,} {what}s over {n:,} rows; {repeated_rows:,} rows belong to a {what} "
            f"seen more than once. " + explain.finding(group).see
        )
        why = explain.finding(group).why
        method = f"Rows counted per value of {names(columns)} (the {what} the profile found)."
        items.append(
            Item(
                "time_and_groups",
                "bars",
                title,
                columns,
                spec,
                Explanation(see, why, _detail(method, [group])),
                n,
                "all",
                [group.id],
            )
        )
    return items


def _gated(view: View) -> Item:
    title = f"How each column relates to {view.outcome}"
    see = f"Not opened yet: opening it is a recorded look at {view.outcome}."
    why = (
        "A pattern seen here is a lead, not a finding. Which columns were expected to relate can "
        "be said first; the chart says when nobody did."
    )
    detail = (
        "Opens only after the seal decision, on the exploration part, as a look recorded in the "
        "study record; drawn with the noise bar of shuffles."
    )
    return Item(
        "outcome",
        "relation",
        title,
        [view.outcome],
        None,
        Explanation(see, why, detail),
        0,
        "exploration",
        gated=True,
    )


def _held(item: Item) -> bool:
    """Whether ``item``'s spec breaks an honesty rule; if so its spec is dropped, the rules kept
    in ``held_back`` and the hold logged."""
    broken = charts.honesty(item.spec) if item.spec is not None else []
    if broken:
        log.warning("chart %r held back: %s", item.title, "; ".join(broken))
        item.spec, item.held_back = None, broken
    return bool(broken)


def story(
    profile: Profile, findings: list[Finding], target: int | None = None, p: Params | None = None
) -> Story:
    """The charts of the table in layer order: ``target`` of them, the column charts chosen by
    the findings that name each column; the other column charts go to ``more``. A chart whose spec
    breaks an honesty rule is not drawn: it goes to ``more`` with no spec and the rules it broke."""
    p = p or Params()
    target = p.chart_target if target is None else target
    view = profile.view
    fixed: dict[str, list[Item]] = {
        "structure": [_structure(profile, findings)],
        "quality": [_quality(view, findings)],
        "relations": _relations(view, findings, p),
        "multivariate": _multivariate(view, findings, p),
        "time_and_groups": _time_and_groups(view, findings, profile, p),
    }
    held: dict[str, list[Item]] = {}
    for layer, got in fixed.items():
        held[layer] = [i for i in got if _held(i)]
        fixed[layer] = [i for i in got if not i.held_back]
    candidates = [c for c in _ranked(view, findings, view.features, p)]
    column_items = [i for c in candidates if (i := column_item(view, c, findings, p)) is not None]
    held["columns"] = [i for i in column_items if _held(i)]
    column_items = [i for i in column_items if not i.held_back]
    room = target - sum(len(v) for v in fixed.values())
    shown = max(p.min_column_charts, min(p.max_column_charts, room))
    fixed["columns"] = column_items[:shown]
    more = [*column_items[shown:], *(i for got in held.values() for i in got)]
    if view.outcome is not None:
        fixed["outcome"] = [_gated(view)]
    items: list[Item] = []
    layers: list[dict[str, str]] = []
    for layer in LAYERS:
        got = fixed.get(layer, [])
        items += got
        if layer == "outcome":
            state = "gated" if got else "not_applicable"
            reason = "opening it is a recorded look" if got else "no outcome is named"
        elif got:
            state, reason = "shown", f"{len(got)} chart{'' if len(got) == 1 else 's'}"
        elif held.get(layer):
            state = "held_back"
            reason = f"{len(held[layer])} broke the honesty rules: in more, with the rules"
        else:
            state, reason = "not_applicable", _not_applicable(layer)
        layers.append({"layer": layer, "state": state, "reason": reason})
    return Story(items, more, layers)


def _not_applicable(layer: str) -> str:
    return {
        "relations": "fewer than two columns to compare",
        "multivariate": "fewer than three numeric columns",
        "time_and_groups": "no numeric column and no repeated unit",
        "columns": "no column has a chart of its own",
    }.get(layer, "nothing to draw")


# ---- the outcome, behind the gate ---------------------------------------------------------------


def _part(gate: SealGate) -> str:
    # no seal (the Workspace went without one) or the seal ``none``: every row was read
    return "all" if gate.seal is None or gate.seal.method == "none" else "exploration"


def outcome_columns(view: View, p: Params) -> list[str]:
    return [*view.numeric, *view.categorical][: p.max_candidates]


def _target(view: View, rows: pd.DataFrame, p: Params) -> tuple[pd.Series, bool]:
    """The outcome on ``rows`` as the check suite reads it: classes, or numbers."""
    return _outcome_values(view, rows)


@dataclass
class OutcomeView:
    item: Item
    prediction: Prediction
    look: Look
    above: list[dict[str, Any]]
    questions: list[dict[str, Any]]
    against_prediction: dict[str, list[str]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "item": self.item.as_dict(),
            "prediction": self.prediction.model_dump(mode="json"),
            "look": self.look.id,
            "above_noise": self.above,
            "against_prediction": self.against_prediction,
            "questions": self.questions,
        }


def outcome_view(
    profile: Profile,
    gate: SealGate,
    *,
    expected: list[str] | None = None,
    note: str | None = None,
    findings: list[Finding] | None = None,
    p: Params | None = None,
    forbidden: frozenset[str] = frozenset(),
) -> OutcomeView:
    """The chart of each column's relation with the outcome, against the noise bar. Refused before
    the seal decision (``NotSealed``), unless the gate may go without one (``allow_unsealed``: it
    then reads every row). The prediction is recorded (an empty one when none was stated, and the
    chart then says ``NO_PREDICTION``), then the look, based on it, then the chart is built."""
    p = p or Params()
    view = profile.view
    if view.outcome is None:
        raise ValueError("no outcome is named")
    if gate.seal is None and not gate.allow_unsealed:
        raise NotSealed("no seal decision yet: the outcome cannot be read")
    seal_id = UNSEALED if gate.seal is None else gate.seal.id
    seed = 0 if gate.seal is None else gate.seal.seed  # the suite's seed when there is no seal
    expected = list(expected or [])
    note = (note or "").strip()
    # a prediction stated first keeps the look honest; without one the chart is made all the
    # same and says so, so no claim forgets it
    unpredicted = not expected and not note
    candidates = outcome_columns(view, p)
    unknown = [c for c in expected if c not in candidates]
    if unknown:
        raise ValueError(f"not a column the chart shows: {', '.join(unknown)}")
    record = gate.record
    prediction = record.append(
        Prediction(
            seal=seal_id,
            columns=candidates,
            expected=expected,
            note=note,
            sequence=record.count(Prediction),
            based_on=[] if gate.seal is None else [gate.seal.id],
        )
    )
    rows = gate.exploration(
        OUTCOME_LOOK,
        [view.outcome, *candidates],
        comparisons=max(1, len(candidates)),
        based_on=[prediction.id],
    )
    look = list(record.items(Look))[-1]
    target, numeric = _target(view, rows, p)
    cells = [(c, view.typed.loc[rows.index, c], c in view.numeric) for c in candidates]
    unit = whole_units(view.raw.loc[rows.index], view.having("unit"))
    answer = leads.scan(
        view.outcome,
        target,
        numeric,
        cells,
        min_cell=p.min_cell,
        max_levels=p.max_levels,
        filled_min=p.filled_min,
        permutations=p.permutations,
        seed=seed,
        level=p.noise_level,
        units=None if unit is None else unit[1],
    )
    bar = answer["noise_bar"]["p_value"]
    bar_strength = None if bar is None else min(-math.log10(max(bar, 1e-300)), p.strength_cap)
    tests = sorted(answer["tests"], key=lambda t: (t["p_value"], t["column"]))
    records = []
    above = []
    for t in tests:
        raw = -math.log10(max(t["p_value"], 1e-300))
        beats = bar is not None and t["p_value"] < bar
        records.append(
            {
                "column": t["column"],
                "strength": min(raw, p.strength_cap),
                "p_value": t["p_value"],
                "rows": t["n"],
                "above_noise": "yes" if beats else "no",
                "capped": "yes" if raw > p.strength_cap else "no",
            }
        )
        if beats:
            above.append({"column": t["column"], "p_value": t["p_value"], "rows": t["n"]})
    part = _part(gate)
    n = len(rows)
    notes = [EXPLORATORY]
    if unpredicted:
        notes.append(NO_PREDICTION)
    if any(r["capped"] == "yes" for r in records):
        notes.append(f"bars longer than {p.strength_cap:g} are drawn at {p.strength_cap:g}")
    if answer["skipped"]:
        notes.append(f"{len(answer['skipped'])} columns not tested")
    if unit is not None:
        drawn = f"whole values of {unit[0]} are shuffled, as rows of one resemble each other"
        notes.append("; ".join(filter(None, (drawn, unit[2]))))
    elif not view.having("unit") and profile.units:
        notes.append(
            f"rows are shuffled one by one: if a value of {names(profile.units)} names one case, "
            "its rows are not independent and the noise bar is too easy to beat"
        )
    title = f"How each column relates to {view.outcome}"
    spec = charts.relation(
        title,
        records,
        bar_strength,
        n=n,
        part=part,
        layer="outcome",
        cap=p.strength_cap,
        notes=notes,
        label=EXPLORATORY,
        look=look.id,
        prediction=prediction.id,
    )
    hit = [c for c in expected if c in {a["column"] for a in above}]
    missed = [c for c in expected if c not in hit]
    unexpected = [a["column"] for a in above if a["column"] not in expected]
    see = f"{len(above)} of {len(tests)} columns relate to {view.outcome} beyond the noise bar" + (
        f"; the strongest is {tests[0]['column']} ({p_text(tests[0]['p_value'])})."
        if tests
        else "."
    )
    if expected:
        see += (
            f" Of the {len(expected)} you expected, {len(hit)} beat the bar"
            + (f" ({names(hit)})" if hit else "")
            + "."
        )
    why = (
        "A relation seen here was found by looking: it is a lead to state as a hypothesis and test "
        "on the rows kept aside, not a result. The noise bar is what the best of all columns "
        "reaches when the outcome is shuffled, so it already pays for looking at every column."
    )
    detail = (
        f"Each column's test with {view.outcome} (Pearson, Welch or one-way F, chi-square, by "
        f"kind) on {rows_word(part)}; noise bar: the {p.noise_level:g} quantile of the smallest p "
        f"value of all columns over {p.permutations} seeded shuffles (single-step minP, Westfall "
        f"and Young 1993), seed {seed}. Look {look.id}, based on prediction "
        f"{prediction.id}."
    )
    item = Item(
        "outcome",
        "relation",
        title,
        [view.outcome, *candidates],
        spec,
        Explanation(see, why, detail),
        n,
        part,
        [look.id, prediction.id],
    )
    _held(item)
    raised = questions(view.outcome, above, findings or [], forbidden=forbidden)
    for q in raised:
        # each kept with where it comes from, so the next stage reads it as raised after looking
        gate.record.append(
            RaisedQuestion(
                text=q["text"], form=q["form"], columns=q["columns"], part=part, look=look.id,
                prediction=prediction.id, based_on=[look.id, prediction.id, *q["based_on"]],
            )
        )  # fmt: skip
    return OutcomeView(
        item,
        prediction,
        look,
        above,
        raised,
        {"beat_the_bar": hit, "did_not": missed, "not_expected": unexpected},
    )


def rows_word(part: str) -> str:
    return "every row" if part == "all" else "the exploration part"


def questions(
    outcome: str,
    above: list[dict[str, Any]],
    findings: list[Finding],
    most: int = 10,
    *,
    forbidden: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Open questions the charts raise: to describe, to predict or to compare. Each is marked as
    generated after looking, so it is never taken for a question stated beforehand. A column
    forbidden as a predictor (known only after the outcome) raises none: a question would hand
    it on as a lead the next stage must not follow."""
    found: list[dict[str, Any]] = []

    def ask(text: str, form: str, columns: list[str], based_on: list[str]) -> None:
        found.append(
            {
                "text": text,
                "form": form,
                "columns": columns,
                "based_on": based_on,
                "note": AFTER_LOOKING,
            }
        )

    for a in [a for a in above if a["column"] not in forbidden][:3]:
        ask(
            f"Does {a['column']} predict {outcome} on the rows kept aside?",
            "predict",
            [a["column"], outcome],
            [],
        )
        ask(
            f"How does {outcome} differ across {a['column']}?",
            "compare",
            [a["column"], outcome],
            [],
        )
    hits = _hits(findings, outcome=True)
    for f in hits:
        if f.kind == "repeated_configuration":
            varies = f.statistics.get("varies", f.columns[0])
            ask(
                f"How much of the spread of {outcome} lies between configurations rather than "
                f"along {varies}?",
                "compare",
                [varies, outcome],
                [f.id],
            )
            break
    for f in hits:
        if f.kind == "missing_word":
            ask(
                f"Who are the rows whose {f.columns[0]} is “{next(iter(f.counts['levels']))}”?",
                "describe",
                [f.columns[0]],
                [f.id],
            )
            break
    for f in hits:
        if f.kind == "outcome_profile" and f.statistics.get("shares"):
            rare = min(f.statistics["shares"], key=f.statistics["shares"].get)
            ask(
                f"How are the rows with {outcome} = {rare} unlike the others?",
                "describe",
                [outcome],
                [f.id],
            )
            break
    return found[:most]


# ---- the lineup ---------------------------------------------------------------------------------


def _seed_of(look: Look) -> int:
    return int(digest([look.id, "lineup"])[:8], 16)


def _groups(
    view: View, rows: pd.DataFrame, column: str, p: Params | None = None
) -> tuple[pd.Series, list[str]]:
    p = p or Params()
    if column in view.numeric:
        x = view.typed.loc[rows.index, column]
        edges = np.unique(np.nanquantile(x.to_numpy(float), np.linspace(0, 1, p.lineup_groups + 1)))
        if len(edges) < 2:
            edges = np.array([x.min(), x.max()])
        codes = np.clip(
            np.searchsorted(edges, x.to_numpy(float), side="right") - 1, 0, len(edges) - 2
        )
        names_ = [f"{edges[i]:.3g}–{edges[i + 1]:.3g}" for i in range(len(edges) - 1)]
        labels = pd.Series([names_[c] for c in codes], index=rows.index).where(x.notna())
        return labels, names_
    labels = _labels(view, column).loc[rows.index]
    counts = labels.value_counts()
    levels = counts.index.tolist()
    kept = [k for k in levels[: p.lineup_groups] if counts[k] >= p.min_cell]
    labels = labels.where(labels.isin(kept), OTHER)
    rest = int((labels == OTHER).sum())
    # "other" of fewer than ``p.min_cell`` rows would tell of those rows: it is not drawn
    return labels, kept + ([OTHER] if rest >= p.min_cell else [])


def lineup(
    profile: Profile,
    gate: SealGate,
    column: str,
    *,
    positive: str | None = None,
    panels: int | None = None,
    p: Params | None = None,
) -> tuple[Lineup, dict[str, Any]]:
    """The chart of the outcome against ``column`` among ``panels - 1`` copies drawn with the
    outcome shuffled over the same rows, numbered 1 to ``panels``. Which one is real is told only
    by ``choose``."""
    p = p or Params()
    panels = p.lineup_panels if panels is None else panels
    view = profile.view
    if view.outcome is None:
        raise ValueError("no outcome is named")
    if column not in [*view.numeric, *view.categorical]:
        raise ValueError(f"{column} is not a column a lineup can show")
    rows = gate.exploration("eda_lineup", [view.outcome, column])
    look = list(gate.record.items(Look))[-1]
    target, numeric = _target(view, rows, p)
    groups, order = _groups(view, rows, column, p)
    held = (target.notna() & groups.notna()).to_numpy()
    y, g = target[held], groups[held].to_numpy()
    if numeric:
        values, what, fmt = y.to_numpy(float), f"mean of {view.outcome}", None
    else:
        text = y.map(cell_key)
        level = positive if positive is not None else text.value_counts().index[-1]
        values = (text == level).to_numpy(float)
        what, fmt = f"share of {view.outcome} = {level}", ".0%"
    seed = _seed_of(look)
    rng = np.random.default_rng(seed)
    real = seed % panels + 1
    records = []
    for panel in range(1, panels + 1):
        drawn = values if panel == real else rng.permutation(values)
        for name in order:
            in_group = g == name
            if in_group.any():
                records.append(
                    {"panel": panel, "group": name, "value": float(drawn[in_group].mean())}
                )
    entry = gate.record.append(
        Lineup(look=look.id, column=column, panels=panels, based_on=[look.id])
    )
    title = f"Which panel is the real {what} across {column}?"
    spec = charts.panels(
        title,
        records,
        group_title=column,
        value_title=what,
        count=panels,
        n=int(held.sum()),
        part=_part(gate),
        layer="outcome",
        fmt=fmt,
        notes=[
            EXPLORATORY,
            f"one panel is real, {panels - 1} have {view.outcome} shuffled",
            *_too_few(len(set(g) - set(order)), "group", p),
        ],
        lineup=entry.id,
    )
    return entry, spec


def real_panel(record: StudyRecord, entry: Lineup) -> int:
    look = next(k for k in record.items(Look) if k.id == entry.look)
    return _seed_of(look) % entry.panels + 1  # type: ignore[arg-type]


def choose(record: StudyRecord, lineup_id: str, chosen: int) -> LineupChoice:
    """Record the panel picked as the real one; a lineup is answered once."""
    entry = next((x for x in record.items(Lineup) if x.id == lineup_id), None)
    if entry is None:
        raise LineupError(f"no lineup {lineup_id}")
    if any(c.lineup == lineup_id for c in record.items(LineupChoice)):  # type: ignore[attr-defined]
        raise LineupError(f"lineup {lineup_id} was already answered")
    if not 1 <= chosen <= entry.panels:  # type: ignore[attr-defined]
        raise LineupError(f"choose a panel from 1 to {entry.panels}")  # type: ignore[attr-defined]
    real = real_panel(record, entry)  # type: ignore[arg-type]
    return record.append(  # type: ignore[return-value]
        LineupChoice(
            lineup=lineup_id, chosen=chosen, real=real, found=chosen == real, based_on=[lineup_id]
        )
    )
