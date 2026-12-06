"""Independent recomputation of the confirmatory estimates of a locked analysis plan.

The pipeline's own replicator reruns the same code, so it finds instability but not a logic
error. This module is a second computation that shares no code with the pipeline: from the
locked plan and the raw file it rebuilds the analysed rows, recomputes each confirmatory
estimate with statsmodels or scipy, and compares the result with the published evidence bundle.

It imports no ``logos_*`` module. It reads only pandas, numpy, statsmodels, scipy and the
standard library. The report holds aggregates only: no row and no cell value.

Run:
    uv run --with statsmodels --with pandas --with scipy python eval/recompute/recompute.py \
        --csv FILE --snapshot dataset_snapshot.json --plan analysis_plan.json \
        --lock lock.json --bundle evidence_bundle.json --out report.json

Exit 0 only when every program and every input check is ``match``. A program the script cannot
reproduce is ``unproven`` and the exit is nonzero; ``unproven`` is never turned into ``match``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy import optimize, stats
from statsmodels.discrete.discrete_model import Logit
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.proportion import confint_proportions_2indep

MATCH, MISMATCH, UNPROVEN = "match", "mismatch", "unproven"

#: A nominal or ordinal column of whole numbers with a range under this is read as a category.
CODED_RANGE = 50
#: The families that fit a number as the outcome: an ordinal outcome of whole numbers is one.
NUMERIC_OUTCOME_FAMILIES = frozenset(
    {
        "linear_regression",
        "mean_difference",
        "rank_difference",
        "anova",
        "kruskal",
        "pearson",
        "spearman",
    }
)
#: Strings a survey file uses for "no answer". The snapshot does not state them.
MISSING_TOKENS = ("NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None", "#N/A")

#: Relative tolerance per family. A linear fit is closed form, so a recomputation must agree to
#: the rounding of the bundle (ten significant digits). A logistic fit stops at the convergence
#: rule of its optimiser, so two correct fits differ by a little more.
TOLERANCE = {
    "linear_regression": 1e-6,
    "logistic_regression": 1e-5,
    "mean_difference": 1e-6,
    "rank_difference": 1e-6,
    "two_proportion": 1e-6,
    "pearson": 1e-6,
    "spearman": 1e-6,
    "anova": 1e-6,
    "kruskal": 1e-6,
    "chi_square": 1e-6,
    "fisher_exact": 1e-6,
}
#: Absolute floor of a comparison of an estimate or an interval limit. The bundle keeps ten
#: significant digits, so a value near zero cannot be compared by ratio alone.
ABSOLUTE_FLOOR = 1e-10
NUMERIC_FIELDS = ("value", "ci_low", "ci_high", "ci90_low", "ci90_high", "p_value")
EXACT_FIELDS = ("metric", "n_used", "residual_df", "min_cell")
#: The metric name each family publishes.
METRICS = {
    "linear_regression": "linear_coefficient",
    "logistic_regression": "log_odds_ratio",
    "mean_difference": "mean_difference",
    "rank_difference": "a12_minus_half",
    "two_proportion": "difference_of_proportions",
    "pearson": "pearson_r",
    "spearman": "spearman_rho",
    "anova": "eta_squared",
    "kruskal": "epsilon_squared",
    "chi_square": "cramers_v",
    "fisher_exact": "log_odds_ratio",
}
CONFIRMATION, EXPLORATION, RESERVE = 1, 0, 2
_MERGED = "\x00merged"  # stands for the levels a release hides; never a real cell


class Unproven(Exception):
    """A computation the script cannot reproduce; the message names columns, never a value."""


# -- reading the file --------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_table(path: Path) -> pd.DataFrame:
    """The file as text: every cell a string, an empty cell or a missing token set to NaN."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        encoding = "latin-1"  # decodes every byte
    head = (raw[:65536].decode(encoding, errors="ignore").splitlines() or [""])[0]
    delimiter = max(",;\t|", key=head.count)
    frame = pd.read_csv(
        path, dtype=str, keep_default_na=False, encoding=encoding, sep=delimiter, header=None
    )
    frame, frame.columns = frame.iloc[1:].reset_index(drop=True), header_names(frame.iloc[0])
    return frame.mask(frame.isin(["", *MISSING_TOKENS]))


def header_names(row: Sequence[Any]) -> list[str]:
    """The column names the plan uses for a header row, as the Platform names them on upload: each
    name trimmed of the spaces and tabs at its edges, an empty one called ``column_<position>``,
    a repeated one ``name__2``, ``name__3`` in order."""
    used: set[str] = set()
    counter: dict[str, int] = {}
    names = []
    for position, raw in enumerate(row):
        name = str(raw).strip() or f"column_{position}"
        candidate = name
        while candidate in used:
            counter[name] = counter.get(name, 1) + 1
            candidate = f"{name}__{counter[name]}"
        used.add(candidate)
        names.append(candidate)
    return names


def _plain(text: str) -> str:
    """Text with typographic quotes made straight, whitespace runs made single, edges trimmed."""
    for curly, straight in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"')):
        text = text.replace(curly, straight)
    return " ".join(text.split())


def clean(
    frame: pd.DataFrame, recipe: dict[str, Any], checks: list[dict[str, Any]]
) -> pd.DataFrame:
    """The frame after the snapshot's cleaning steps. ``Unproven`` for a step this script does
    not reproduce."""
    out = frame.copy()
    by_id = {c.get("id"): c for c in checks}
    tidied: set[str] = set()  # a rule lists levels as the file spells them, the cells changed
    for step in recipe.get("steps") or []:
        kind, column = step.get("kind"), step.get("column")
        if column not in out.columns:
            raise Unproven(f"a cleaning step names the column {column}, which the file lacks")
        if kind == "set_missing_codes":
            out[column] = out[column].mask(
                _code_cells(out[column], [str(c) for c in step.get("codes") or []])
            )
        elif kind == "drop_duplicate_rows":
            # a row equal to an earlier row in every column goes; a row that shares an id but
            # differs in a value stays
            out = out.drop_duplicates().reset_index(drop=True)
        elif kind == "normalise_text":
            out[column] = out[column].map(lambda v: _plain(v) if isinstance(v, str) else v)
            tidied.add(column)
        elif kind == "set_invalid_missing":
            check = by_id.get(step.get("check_id"))
            if check is not None and check.get("kind") == "levels":
                listed = [str(v) for v in (check.get("params") or {}).get("allowed") or []]
                allowed = {_alias(_plain(v) if column in tidied else v) for v in listed}
                text = _cells(out[column])
                out[column] = out[column].mask(text.notna() & ~text.map(_alias).isin(allowed))
                continue
            if check is None or check.get("kind") != "range":
                raise Unproven(f"the cleaning of {column} uses a check this script cannot read")
            numbers = pd.to_numeric(out[column], errors="coerce")
            low, high = (
                (check.get("params") or {}).get("min"),
                (check.get("params") or {}).get("max"),
            )
            bad = pd.Series(False, index=out.index)
            if low is not None:
                bad |= numbers < low
            if high is not None:
                bad |= numbers > high
            out[column] = out[column].mask(bad)
        else:
            raise Unproven(f"the cleaning step {kind} is not reproduced by this script")
    return out


# -- the split ---------------------------------------------------------------------------------


def _unit_ids(units: pd.Series) -> tuple[np.ndarray, int]:
    """The unit of each row as a number, and how many units there are. A unit is the cell as
    stripped text with a number written ``7.0`` as ``7``; the distinct units are numbered in the
    sorted order of that text. A row with an empty or missing cell is a unit of its own, numbered
    after the others in row order."""
    texts: list[str | None] = []
    for cell in units:
        text = None if pd.isna(cell) else str(cell).strip()
        if text:
            try:
                number = float(text)
            except ValueError:
                number = math.nan
            if math.isfinite(number):
                text = str(int(number)) if number.is_integer() else repr(number)
        texts.append(text or None)
    order = {text: i for i, text in enumerate(sorted({t for t in texts if t is not None}))}
    ids = np.empty(len(texts), dtype=np.int64)
    count = len(order)
    for row, text in enumerate(texts):
        if text is None:
            ids[row] = count
            count += 1
        else:
            ids[row] = order[text]
    return ids, count


#: Rows that repeat each other count as copies only above what chance explains: the repeated rows
#: are compared with those after each column is shuffled on its own (seeded, so a table gives the
#: same count wherever it is read); a real excess passes this many standard deviations.
CHANCE_SHUFFLES = 20
CHANCE_SPREADS = 3.0
CHANCE_SEED = 20240501
#: A split that names no copy rule was drawn with the legacy one: the columns that read as an id,
#: the unit column and every column that differs on every row took no part in telling a copy.
LEGACY_COPY_RULE = "pattern"
ID_WORDS = ("id", "uuid", "key")


def _is_id_name(name: str) -> bool:
    """A column name that reads as an id, a uuid or a key: the word closes the name, alone or after
    an underscore, or ``Id`` or ``ID`` closes a name after a lowercase letter."""
    lowered = name.lower()
    if any(lowered == w or lowered.endswith("_" + w) for w in ID_WORDS):
        return True
    return len(name) > 2 and name[-2:] in ("Id", "ID") and "a" <= name[-3] <= "z"


def _pattern_codes(frame: pd.DataFrame, skip: set[str], legacy: bool) -> np.ndarray | None:
    """The pattern of every row as integer codes, one column per compared column. A skipped column
    takes no part; None when no column is compared. A column that differs on every row is
    compared: rows with distinct ids are distinct records, and only an exact duplicate is a copy.
    The legacy rule drops such a column."""
    names = [
        c
        for c in frame.columns
        if c not in skip
        and not (legacy and len(frame) > 1 and frame[c].nunique(dropna=False) == len(frame))
    ]
    if not names or len(frame) < 2:
        return None
    return np.column_stack([pd.factorize(frame[c])[0] for c in names])


def _repeats(codes: np.ndarray) -> int:
    return int(pd.DataFrame(codes).duplicated().sum())


def _copy_classes(frame: pd.DataFrame, skip: set[str], legacy: bool) -> np.ndarray | None:
    """The class of every row among the rows identical in every compared column, numbered in order
    of first appearance; None when the rows repeat only by chance."""
    codes = _pattern_codes(frame, skip, legacy)
    if codes is None:
        return None
    observed = _repeats(codes)
    if observed == 0:
        return None
    rng = np.random.default_rng(CHANCE_SEED)
    chance = [
        _repeats(np.column_stack([rng.permutation(codes[:, j]) for j in range(codes.shape[1])]))
        for _ in range(CHANCE_SHUFFLES)
    ]
    if not observed - float(np.mean(chance)) > CHANCE_SPREADS * float(np.std(chance)):
        return None
    return pd.DataFrame(codes).groupby(list(range(codes.shape[1])), sort=False).ngroup().to_numpy()


def _shared_draws(
    ids: np.ndarray,
    count: int,
    frame: pd.DataFrame,
    units: pd.Series | None,
    outcomes: Sequence[str],
    legacy: bool,
) -> np.ndarray:
    """The draw of each row when rows that are copies of each other share one: the units (or rows)
    holding copies of one row are joined, and each joined set draws as its lowest number. The
    values of ``outcomes`` take no part in telling a copy."""
    skip = set(outcomes)
    if legacy:
        skip |= {str(c) for c in frame.columns if _is_id_name(str(c))}
        if units is not None and units.name is not None:
            skip.add(str(units.name))
    classes = _copy_classes(frame, skip, legacy)
    if classes is None:
        return ids
    lowest = pd.Series(ids).groupby(classes).transform("min").to_numpy()
    parent = list(range(count))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in set(zip(ids.tolist(), lowest.tolist(), strict=True)):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([root(i) for i in range(count)], dtype=np.int64)[ids]


def part_labels(
    n_rows: int,
    sha256: str,
    fractions: dict[str, float],
    units: pd.Series | None = None,
    frame: pd.DataFrame | None = None,
    outcomes: Sequence[str] = (),
    copy_rule: str | None = None,
) -> np.ndarray:
    """A part per row (0 exploration, 1 confirmation, 2 reserve), drawn from the file's digest:
    the first eight hex digits seed a generator; the exploration rows are the first draw; the
    reserve rows are a second draw, seeded with the pair (seed, 1), among the rest. With ``units``
    (the unit column of every row) each unit is drawn once, in the sorted order of its text, and
    every row of the unit gets its part. With ``frame`` (the table) rows that are copies of each
    other in every column but ``outcomes`` are drawn once too: with ``copy_rule`` "identity" every
    other column, with none (a split stored before the rule) the legacy columns only."""
    seed = int(sha256[:8], 16)
    explore = float(fractions.get("exploration", 0.0))
    reserve = float(fractions.get("reserve", 0.0))
    if units is None:
        ids, draws = np.arange(n_rows), n_rows
    else:
        ids, draws = _unit_ids(units)
    shared = (
        ids
        if frame is None
        else _shared_draws(ids, draws, frame, units, outcomes, copy_rule != "identity")
    )
    labels = np.full(draws, CONFIRMATION, dtype=np.int8)
    is_exploration = np.zeros(draws, dtype=bool)
    if explore:
        is_exploration = np.random.default_rng(seed).random(draws) < explore
        labels[is_exploration] = EXPLORATION
    if reserve:
        draw = np.random.default_rng([seed, 1]).random(draws) < reserve / (1 - explore)
        labels[draw & ~is_exploration] = RESERVE
    return labels[shared]


def _units_of(frame: pd.DataFrame, column: str | None) -> pd.Series | None:
    """The unit column a split by unit names; None for a split by row."""
    if column is None:
        return None
    if column not in frame.columns:
        raise Unproven(f"the split is by unit {column}, a column the file lacks")
    return frame[column]


def _snapshot_unit(split: dict[str, Any]) -> str | None:
    """The unit column of a snapshot's split; None when it is by row or states no method."""
    return split.get("unit_column") if split.get("method") == "by_unit" else None


def labels_digest(labels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(labels, dtype=np.int8).tobytes()).hexdigest()


# -- the levels a release shows ----------------------------------------------------------------


def _alias(text: str) -> str:
    """A number written as text in its short form (``7.0`` is ``7``); other text unchanged."""
    try:
        number = float(text)
    except (ValueError, OverflowError):
        return text
    return str(int(number)) if number.is_integer() else repr(number)


def _cells(series: pd.Series) -> pd.Series:
    """Cells as stripped text with an empty cell missing."""
    text = series.map(lambda v: np.nan if pd.isna(v) else str(v).strip()).astype(object)
    return text.mask(text == "")


def _code_cells(series: pd.Series, codes: list[str]) -> pd.Series:
    """The cells that hold one of the codes however the file spells them: the code ``-99`` is also
    the cell ``-99.0`` and ``" -99 "``."""
    text = _cells(series)
    coded = text.isin(codes)
    numbers = []
    for code in codes:
        try:
            numbers.append(float(code))
        except ValueError:
            continue
    if numbers:
        coded |= pd.to_numeric(text, errors="coerce").isin(numbers)
    return coded


def _in_population(frame: pd.DataFrame, population: list[dict[str, Any]]) -> pd.Series:
    keep = pd.Series(True, index=frame.index)
    for rule in population:
        name = rule["variable"]
        if name not in frame.columns:
            raise Unproven(f"a population filter names the column {name}, which the file lacks")
        if rule.get("levels"):
            wanted = {_alias(str(v).strip()) for v in rule["levels"]}
            keep &= _cells(frame[name]).map(lambda t: t if pd.isna(t) else _alias(t)).isin(wanted)
        if rule.get("min") is not None or rule.get("max") is not None:
            numbers = pd.to_numeric(_cells(frame[name]), errors="coerce")
            keep &= numbers.notna()
            if rule.get("min") is not None:
                keep &= numbers >= rule["min"]
            if rule.get("max") is not None:
                keep &= numbers <= rule["max"]
    return keep


def _unmeasured(frame: pd.DataFrame, rule: dict[str, Any]) -> pd.Series:
    """The rows where the column holds the value the researcher read as unmeasured and any of the
    earlier columns is above 0."""
    names = [rule["variable"], *rule["when_above"]]
    if absent := [n for n in names if n not in frame.columns]:
        raise Unproven(f"a row rule names the column {absent[0]}, which the file lacks")
    numbers = {n: pd.to_numeric(_cells(frame[n]), errors="coerce") for n in names}
    earlier = pd.DataFrame({n: numbers[n] > 0 for n in rule["when_above"]}).any(axis=1)
    return (numbers[rule["variable"]] == rule["value"]) & earlier


def shown_levels(counts: pd.Series, given: list[str], min_cell: int, max_levels: int) -> list[str]:
    """The levels a release names: the given levels that no row holds or at least ``min_cell``
    rows hold, then the other levels of at least ``min_cell`` rows by falling count (ties by
    label), at most ``max_levels``. When the hidden levels hold fewer than ``min_cell`` rows
    together, the smallest shown level joins them."""
    shown: list[str] = []
    for level in given:
        n = int(counts.get(level, 0))
        if (n == 0 or n >= min_cell) and level not in shown:
            shown.append(level)
    rest = sorted(
        (str(k) for k, n in counts.items() if n >= min_cell and k not in shown),
        key=lambda k: (-int(counts[k]), k),
    )
    shown = (shown + rest)[:max_levels]
    hidden = int(counts[~counts.index.isin(shown)].sum())
    while 0 < hidden < min_cell:
        joinable = [k for k in shown if int(counts.get(k, 0)) > 0]
        if not joinable:
            break
        smallest = min(reversed(joinable), key=lambda k: int(counts[k]))
        shown.remove(smallest)
        hidden += int(counts[smallest])
    return shown


def _coded(rows: pd.Series) -> bool:
    """Whether a numeric column holds whole-number codes of a short range, which the data card
    reads as a category when the dictionary calls its measure nominal or ordinal."""
    numbers = pd.to_numeric(_cells(rows), errors="coerce").dropna()
    if numbers.empty or (numbers != numbers.round()).any():
        return False
    return bool(numbers.max() - numbers.min() < CODED_RANGE)


class Release:
    """What the plan's logged release of a hypothesis says about each of its columns: numeric or
    categorical, and for a categorical column the levels shown, the rest being one merged group."""

    def __init__(
        self, frame: pd.DataFrame, args: dict[str, Any], measures: dict[str, str] | None = None
    ) -> None:
        self.kind: dict[str, str] = {}
        self.shown: dict[str, list[str]] = {}
        self.merged: dict[str, bool] = {}
        #: the columns of numbers whose measure is ordinal: one number when only a covariate
        self.ordinal = {
            c["name"]
            for c in args["columns"]
            if c["kind"] == "numeric" and (measures or {}).get(c["name"]) == "ordinal"
        }
        read = frame
        if args.get("rows"):
            # the release read only the named parts of the split, chosen before the population
            asked = args["rows"]
            codes = {"exploration": EXPLORATION, "confirmation": CONFIRMATION, "reserve": RESERVE}
            if not set(asked["parts"]) <= set(codes):
                raise Unproven("the release names a part of the split this script does not know")
            labels = part_labels(
                len(frame),
                str(asked["seed_sha256"]),
                asked["fractions"],
                _units_of(frame, asked.get("unit_column")),
                frame,
                asked.get("outcomes") or (),
                asked.get("copy_rule"),
            )
            read = frame[np.isin(labels, [codes[p] for p in asked["parts"]])]
        rows = read[_in_population(read, args.get("population") or [])]
        for column in args["columns"]:
            name = column["name"]
            if name not in frame.columns:
                raise Unproven(f"the release names the column {name}, which the file lacks")
            if column.get("missing"):
                raise Unproven(
                    f"the release lists missing codes for {name}; the plan does not say whether "
                    "the analysis applies them"
                )
            coded = (
                column["kind"] == "numeric"
                and (measures or {}).get(name) in ("nominal", "ordinal")
                and _coded(rows[name])
            )
            self.kind[name] = "categorical" if coded else column["kind"]
            if self.kind[name] != "categorical":
                continue
            text = _cells(rows[name]).dropna().map(_alias)
            counts = text.value_counts()
            given = [_alias(str(v).strip()) for v in column.get("levels") or []]
            shown = (
                list(counts.index)
                if coded
                else shown_levels(counts, given, int(args["min_cell"]), int(args["max_levels"]))
            )
            self.shown[name] = shown
            self.merged[name] = bool((~counts.index.isin(shown)).any())

    def column(self, frame: pd.DataFrame, name: str, *, covariate: bool = False) -> pd.Series:
        """The column as the analysis reads it: floats for a numeric column, and for an ordinal
        column of numbers that is only a ``covariate``; for a categorical one, text where every
        level the release hides is the merged group."""
        if name not in self.kind:
            raise Unproven(f"the release does not describe the column {name}")
        if self._as_number(name, covariate):
            numbers = pd.to_numeric(_cells(frame[name]), errors="coerce").astype(float)
            return numbers.mask(~np.isfinite(numbers))
        text = self._text(frame, name)
        hidden = text.notna() & ~text.isin(set(self.shown[name]))
        return text.mask(hidden, _MERGED if self.merged[name] else np.nan)

    def _as_number(self, name: str, covariate: bool) -> bool:
        return self.kind[name] == "numeric" or (covariate and name in self.ordinal)

    def _text(self, frame: pd.DataFrame, name: str) -> pd.Series:
        text = _cells(frame[name])
        return text.map(lambda t: t if pd.isna(t) else _alias(t))

    def unseen(self, frame: pd.DataFrame, name: str, *, covariate: bool = False) -> pd.Series:
        """The rows holding a level of a categorical column that the release never showed while
        it hid nothing, so the analysis has no group to place them in and drops them."""
        if self._as_number(name, covariate) or self.merged[name]:
            return pd.Series(False, index=frame.index)
        text = self._text(frame, name)
        return text.notna() & ~text.isin(set(self.shown[name]))


# -- one program -------------------------------------------------------------------------------


def _numeric(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    parsed = pd.to_numeric(series.mask(series == _MERGED), errors="coerce")
    if parsed[series.notna() & (series != _MERGED)].isna().any():
        raise Unproven(f"the column {name} holds labels that are not numbers")
    return parsed.astype(float)


#: The transforms that derive a column from two others.
_PAIR_KINDS = ("ratio", "difference", "product")


def _apply_transform(cols: dict[str, pd.Series], t: dict[str, Any]) -> str | None:
    """Run one transform on ``cols``; returns the name of a binarized output."""
    kind, names, into = t["kind"], t["variables"], t.get("into")
    if kind in ("scale_sum", "scale_mean"):
        if not into:
            raise Unproven(f"the {kind} transform names no output column")
        if scores := t.get("scores"):
            aliases = {_alias(label): score for label, score in scores.items()}
            if any(aliases[_alias(label)] != score for label, score in scores.items()):
                raise Unproven("the ordered score labels collapse to conflicting numeric aliases")
            cols[into] = cols[names[0]].map(aliases)
        else:
            parts = pd.concat([_numeric(cols[n], n) for n in names], axis=1)
            total = parts.sum(axis=1, skipna=False)
            cols[into] = total / len(names) if kind == "scale_mean" else total
    elif kind in _PAIR_KINDS:
        if not into or len(names) != 2:
            raise Unproven(f"the {kind} transform needs two columns and an output name")
        first, second = (_numeric(cols[n], n) for n in names)
        if kind == "ratio":
            # a row with a 0 divisor has no ratio: it is left empty, not made infinite
            cols[into] = (first / second.where(second != 0)).where(np.isfinite)
        else:
            cols[into] = first - second if kind == "difference" else first * second
    elif kind == "log":
        for n in names:
            values = _numeric(cols[n], n)
            cols[into if into and len(names) == 1 else n] = np.log(values.where(values > 0))
    elif kind == "at_least":
        if not into or len(names) != 1 or t.get("cut") is None:
            raise Unproven("the at_least transform needs one column, a cut and an output name")
        values = _numeric(cols[names[0]], names[0])
        # 1 at or above the cut the plan fixed, 0 below it; an empty cell stays empty
        cols[into] = (values >= float(t["cut"])).astype(float).where(values.notna())
    elif kind == "zscore":
        for n in names:
            values = _numeric(cols[n], n)
            spread = values.std(ddof=1)
            ok = bool(spread) and np.isfinite(spread)
            cols[into if into and len(names) == 1 else n] = (
                (values - values.mean()) / spread if ok else values * np.nan
            )
    elif kind == "collapse":
        n = names[0]
        merged = "+".join(t["levels"])
        cols[into or n] = cols[n].where(~cols[n].isin(t["levels"]), merged)
    elif kind == "binarize":
        n = names[0]
        text = cols[n]
        out = text.where(text.isna(), np.where(text.isin(t["levels"]), "1", "0"))
        if against := t.get("against"):
            # a row of a label neither named nor compared against is left out of the comparison
            out = out.where(text.isin([*t["levels"], *against]))
        cols[into or n] = out
        return into or n
    else:
        raise Unproven(f"the {kind} transform is not reproduced by this script")
    return None


def analysed_frame(
    program: dict[str, Any], table: pd.DataFrame, labels: np.ndarray, release: Release
) -> tuple[pd.DataFrame, dict[str, Any], int]:
    """The complete-case frame of a program: its part, its population, its transforms, then the
    rows with a value in every variable the program names. The program comes back with the
    reference and event levels a binarized variable defaults to, and the count of rows left out
    only because a categorical column held a level the release never showed."""
    part = program.get("rows") or "confirmation"
    keep = {
        "confirmation": labels == CONFIRMATION,
        "exploration": labels == EXPLORATION,
        "all": np.ones(len(labels), dtype=bool),
    }.get(part)
    if keep is None:
        raise Unproven("the program names a part of the split this script does not know")
    kept = table.loc[keep]
    for rule in program.get("population") or []:
        kept = kept.loc[_in_population(kept, [rule]).to_numpy()]
    for rule in program.get("drop_rows") or []:
        kept = kept.loc[~_unmeasured(kept, rule).to_numpy()]
    names = list(dict.fromkeys([*program["outcome"], *program["exposure"], *program["covariates"]]))
    transforms = program.get("transforms") or []
    # columns the program does not use but every design of its hypothesis must have a value in, so
    # that a design and its forks read the same rows
    shared = [n for n in program.get("complete_on") or [] if n not in names]
    # a transform that writes a column of the table in place (an ordered scale read as numbers)
    # reads that column first: only a name the release does not describe is made by a transform
    produced = {t["into"] for t in transforms if t.get("into")} - set(release.kind)
    needed = {n for n in [*names, *shared] if n not in produced} | {
        n for t in transforms for n in t["variables"] if n not in produced
    }
    roles = {
        *program["outcome"],
        *program["exposure"],
        *(n for t in transforms for n in t["variables"]),
    }
    adjusting = {*program["covariates"], *shared} - roles
    # a column a scale transform sums is read as numbers, as an ordinal covariate is: a score the
    # release never showed is still a score
    scales = [
        t for t in transforms if t["kind"] in ("scale_sum", "scale_mean", "at_least", *_PAIR_KINDS)
    ]
    summed = {n for t in scales for n in t["variables"]}
    # the outcome of a family that fits a number is read as numbers when its measure is ordinal,
    # unless the exposure or a transform reads the same column
    read = {*program["exposure"], *(n for t in transforms for n in t["variables"])}
    scored = (
        {n for n in program["outcome"] if n not in read}
        if program.get("family") in NUMERIC_OUTCOME_FAMILIES
        else set()
    )
    as_number = adjusting | summed | scored
    cols = {n: release.column(kept, n, covariate=n in as_number) for n in sorted(needed)}
    unseen = {n: release.unseen(kept, n, covariate=n in as_number) for n in needed}
    for rule in program.get("missing_codes") or []:
        if rule["variable"] in cols:
            # a code the researcher read as missing is a missing cell before any transform reads it
            name = rule["variable"]
            cols[name] = cols[name].mask(_numeric(cols[name], name).isin(rule["codes"]))
    binarized: set[str] = set()
    for t in transforms:
        if any(n not in cols for n in t["variables"]):
            raise Unproven("a transform reads a column the program does not prepare")
        made = _apply_transform(cols, t)
        if made:
            binarized.add(made)
    if any(n not in cols for n in names):
        raise Unproven("the program names a column that no step prepares")
    if program.get("reference_level") is None and program["exposure"][0] in binarized:
        program = {**program, "reference_level": "0"}
    if program.get("reference_level") is not None:
        program = {**program, "reference_level": _alias(str(program["reference_level"]))}
    if program.get("event_level") is None and program["outcome"][0] in binarized:
        program = {**program, "event_level": "1"}
    frame = pd.DataFrame({n: cols[n] for n in names})
    # the rows that would be complete but for an unseen level
    none = pd.Series(False, index=kept.index)
    missing = pd.DataFrame({n: cols[n].isna() & ~unseen.get(n, none) for n in names}).any(axis=1)
    held = pd.DataFrame({n: unseen.get(n, none) for n in names}).any(axis=1)
    frame = frame.dropna(how="any")
    if shared:
        absent = pd.DataFrame({n: cols[n].isna() for n in shared}).any(axis=1)
        frame = frame.loc[~absent.loc[frame.index].to_numpy()]
    return frame, program, int((held & ~missing).sum())


# -- estimators --------------------------------------------------------------------------------


def _interval(value: float, se: float, level: float, df: float | None) -> tuple[float, float]:
    tail = 1 - (1 - level) / 2
    quantile = float(stats.norm.ppf(tail) if df is None else stats.t.ppf(tail, df))
    return value - quantile * se, value + quantile * se


def _wald(
    metric: str,
    value: float,
    se: float,
    p: float,
    n: int,
    alpha: float,
    df: float | None,
    min_cell: int | None,
) -> dict[str, Any]:
    low, high = _interval(value, se, 0.95, df)
    low90, high90 = _interval(value, se, 1 - 2 * alpha, df)
    return {
        "metric": metric,
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low90,
        "ci90_high": high90,
        "p_value": float(min(max(p, 0.0), 1.0)),
        "n_used": n,
        "residual_df": None if df is None else int(df),
        "min_cell": min_cell,
    }


def _is_number(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _two_levels(frame: pd.DataFrame, program: dict[str, Any]) -> tuple[pd.Series, str]:
    """The exposure column and its other level; the reference must be one of exactly two."""
    exposure = frame[program["exposure"][0]]
    levels = sorted(exposure.astype(str).unique())
    reference = program.get("reference_level")
    if _is_number(exposure) or len(levels) != 2 or reference not in levels:
        raise Unproven("the exposure does not show exactly two levels including the reference")
    (other,) = set(levels) - {reference}
    return exposure.astype(str), other


def _design(frame: pd.DataFrame, program: dict[str, Any]) -> tuple[np.ndarray, int | None]:
    """The constant, the exposure and the covariates (a categorical covariate as indicator
    columns against its first level in sorted order). Returns the matrix and the smallest
    exposure level count."""
    exposure = frame[program["exposure"][0]]
    if _is_number(exposure):
        columns = [exposure.astype(float).to_numpy()]
        smallest = None
    else:
        text, other = _two_levels(frame, program)
        columns = [(text != program["reference_level"]).astype(float).to_numpy()]
        smallest = int(text.value_counts().min())
    for name in program["covariates"]:
        covariate = frame[name]
        if _is_number(covariate):
            columns.append(covariate.astype(float).to_numpy())
            continue
        dummies = pd.get_dummies(covariate.astype(str), dtype=float).iloc[:, 1:]
        columns.extend(dummies.loc[:, dummies.nunique() > 1].to_numpy().T)
    return np.column_stack([np.ones(len(frame)), *columns]), smallest


def _outcome_numbers(frame: pd.DataFrame, program: dict[str, Any]) -> np.ndarray:
    outcome = frame[program["outcome"][0]]
    if not _is_number(outcome):
        raise Unproven("the outcome is not a number")
    return outcome.astype(float).to_numpy()


#: The CR1 factor G / (G - 1) * (n - 1) / (n - k) of Liang and Zeger (1986), as Stata and
#: ``sandwich::vcovCL(type = "HC1")`` apply it.
CR1 = {"use_correction": True, "df_correction": True}
#: The name a published result gives to standard errors clustered by a repeated unit.
CLUSTERED = "cluster_cr1"


def linear_regression(
    frame: pd.DataFrame, program: dict[str, Any], units: np.ndarray | None = None
) -> dict[str, Any]:
    exog, smallest = _design(frame, program)
    y = _outcome_numbers(frame, program)
    if len(y) - np.linalg.matrix_rank(exog) < 1:
        raise Unproven("too few rows for the model")
    if units is None:
        fit = OLS(y, exog).fit(cov_type="HC3", use_t=True)
        df = float(fit.df_resid)
    else:
        fit = OLS(y, exog).fit(cov_type="cluster", cov_kwds={"groups": units, **CR1}, use_t=True)
        df = float(len(np.unique(units)) - 1)
    return _wald(
        "linear_coefficient",
        float(fit.params[1]),
        float(fit.bse[1]),
        float(fit.pvalues[1]),
        int(fit.nobs),
        program["alpha"],
        df,
        smallest,
    )


def _rows_that_inform(frame: pd.DataFrame, program: dict[str, Any], y: np.ndarray) -> np.ndarray:
    """The rows left once every level of a categorical covariate whose rows all hold one outcome
    level is taken out, again until none is left. Such a level's coefficient has no finite
    value; the maximum likelihood fit of the other coefficients is the fit on the other rows."""
    keep = np.ones(len(frame), dtype=bool)
    labels = [
        frame[name].astype(str).to_numpy()
        for name in program["covariates"]
        if not _is_number(frame[name])
    ]
    while True:
        before = int(keep.sum())
        for column in labels:
            for level in np.unique(column[keep]):
                rows = keep & (column == level)
                if np.all(y[rows] == y[rows][0]):
                    keep &= ~rows
        if int(keep.sum()) == before:
            return keep


def logistic_regression(
    frame: pd.DataFrame, program: dict[str, Any], units: np.ndarray | None = None
) -> dict[str, Any]:
    outcome = frame[program["outcome"][0]]
    event = program.get("event_level")
    seen = set(outcome.astype(str).unique())
    if _is_number(outcome) or event is None or len(seen) != 2 or event not in seen:
        raise Unproven("the outcome does not show exactly two levels including the event level")
    y = (outcome.astype(str) == event).astype(float).to_numpy()
    keep = _rows_that_inform(frame, program, y)
    if not keep.all():
        frame, y = frame[keep], y[keep]
        units = None if units is None else units[keep]
        if frame.empty or any(
            frame[name].nunique() < 2
            for name in program["covariates"]
            if not _is_number(frame[name])
        ):
            raise Unproven("the logistic fit separates on its covariates")
        outcome = frame[program["outcome"][0]]
    exog, _ = _design(frame, program)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = Logit(y, exog).fit(
            method="newton",
            maxiter=200,
            disp=0,
            **(
                {}
                if units is None
                else {"cov_type": "cluster", "cov_kwds": {"groups": units, **CR1}}
            ),
        )
    if not fit.mle_retvals.get("converged", True):
        raise Unproven("the logistic fit did not converge")
    exposure = frame[program["exposure"][0]]
    if _is_number(exposure):
        smallest = int(outcome.value_counts().min())
    else:
        smallest = int(pd.crosstab(exposure, outcome).to_numpy().min())
    return _wald(
        "log_odds_ratio",
        float(fit.params[1]),
        float(fit.bse[1]),
        float(fit.pvalues[1]),
        int(fit.nobs),
        program["alpha"],
        None,
        smallest,
    )


def _groups(frame: pd.DataFrame, program: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    text, other = _two_levels(frame, program)
    y = _outcome_numbers(frame, program)
    return y[(text == other).to_numpy()], y[(text == program["reference_level"]).to_numpy()]


def mean_difference(frame: pd.DataFrame, program: dict[str, Any]) -> dict[str, Any]:
    other, reference = _groups(frame, program)
    if len(other) < 2 or len(reference) < 2:
        raise Unproven("a group has fewer than two rows")
    parts = (other.var(ddof=1) / len(other), reference.var(ddof=1) / len(reference))
    se = math.sqrt(sum(parts))
    if se == 0:
        raise Unproven("both groups have no spread")
    df = sum(parts) ** 2 / (parts[0] ** 2 / (len(other) - 1) + parts[1] ** 2 / (len(reference) - 1))
    diff = float(other.mean() - reference.mean())
    p = float(2 * stats.t.sf(abs(diff / se), df))
    found = _wald(
        "mean_difference",
        diff,
        se,
        p,
        len(other) + len(reference),
        program["alpha"],
        df,
        min(len(other), len(reference)),
    )
    found["residual_df"] = None  # the Welch degrees of freedom are not an integer count
    return found


def rank_difference(frame: pd.DataFrame, program: dict[str, Any]) -> dict[str, Any]:
    """The probability that a value of the other level exceeds one of the reference level (ties
    half), minus one half; Hanley and McNeil standard error; Mann-Whitney two-sided p value."""
    other, reference = _groups(frame, program)
    n1, n2 = len(other), len(reference)
    if n1 < 1 or n2 < 1:
        raise Unproven("a group is empty")
    ranks = stats.rankdata(np.concatenate([other, reference]))
    a12 = (ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)
    q1, q2 = a12 / (2 - a12), 2 * a12**2 / (1 + a12)
    variance = (a12 * (1 - a12) + (n1 - 1) * (q1 - a12**2) + (n2 - 1) * (q2 - a12**2)) / (n1 * n2)
    se = math.sqrt(max(variance, 0.0))
    value = float(a12 - 0.5)

    def limits(level: float) -> tuple[float, float]:
        half = float(stats.norm.ppf(1 - (1 - level) / 2)) * se
        return max(-0.5, value - half), min(0.5, value + half)

    low, high = limits(0.95)
    low90, high90 = limits(1 - 2 * program["alpha"])
    p = float(stats.mannwhitneyu(other, reference, alternative="two-sided").pvalue)
    return {
        "metric": "a12_minus_half",
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low90,
        "ci90_high": high90,
        "p_value": p,
        "n_used": n1 + n2,
        "residual_df": None,
        "min_cell": min(n1, n2),
    }


def two_proportion(frame: pd.DataFrame, program: dict[str, Any]) -> dict[str, Any]:
    text, other = _two_levels(frame, program)
    outcome = frame[program["outcome"][0]]
    event = program.get("event_level")
    seen = set(outcome.astype(str).unique())
    if _is_number(outcome) or event is None or len(seen) != 2 or event not in seen:
        raise Unproven("the outcome does not show exactly two levels including the event level")
    happened = (outcome.astype(str) == event).to_numpy()
    first, second = (text == other).to_numpy(), (text == program["reference_level"]).to_numpy()
    x1, n1, x2, n2 = (
        int(happened[first].sum()),
        int(first.sum()),
        int(happened[second].sum()),
        int(second.sum()),
    )

    def newcombe(level: float) -> tuple[float, float]:
        low, high = confint_proportions_2indep(
            x1, n1, x2, n2, method="newcomb", compare="diff", alpha=1 - level
        )
        return float(low), float(high)

    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    diff = x1 / n1 - x2 / n2
    low, high = newcombe(0.95)
    low90, high90 = newcombe(1 - 2 * program["alpha"])
    return {
        "metric": "difference_of_proportions",
        "value": diff,
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low90,
        "ci90_high": high90,
        "p_value": 1.0 if se == 0 else 2 * float(stats.norm.sf(abs(diff) / se)),
        "n_used": n1 + n2,
        "residual_df": None,
        "min_cell": min(x1, n1 - x1, x2, n2 - x2),
    }


def _correlation(frame: pd.DataFrame, program: dict[str, Any], method: str) -> dict[str, Any]:
    x_series, y_series = frame[program["exposure"][0]], frame[program["outcome"][0]]
    if not (_is_number(x_series) and _is_number(y_series)):
        raise Unproven("a correlation needs a numeric exposure and a numeric outcome")
    x, y = x_series.astype(float).to_numpy(), y_series.astype(float).to_numpy()
    n = len(x)
    if n < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise Unproven("too few rows or no spread for a correlation")
    r = float((stats.pearsonr if method == "pearson_r" else stats.spearmanr)(x, y).statistic)
    if abs(r) >= 1:
        p, ci, ci90 = 0.0, (r, r), (r, r)
    else:
        p = float(2 * stats.t.sf(abs(r * math.sqrt((n - 2) / (1 - r**2))), n - 2))

        def limits(level: float) -> tuple[float, float]:
            half = float(stats.norm.ppf(1 - (1 - level) / 2)) / math.sqrt(n - 3)
            return math.tanh(math.atanh(r) - half), math.tanh(math.atanh(r) + half)

        ci, ci90 = limits(0.95), limits(1 - 2 * program["alpha"])
    return {
        "metric": method,
        "value": r,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "ci90_low": ci90[0],
        "ci90_high": ci90[1],
        "p_value": p,
        "n_used": n,
        "residual_df": n - 2,
        "min_cell": None,
    }


def _noncentrality_limits(survival: Callable[[float], float], level: float) -> tuple[float, float]:
    """The noncentrality parameters at which the observed statistic sits at the upper and the
    lower tail of its distribution (the Steiger inversion). ``survival`` is the survival function
    of the statistic at the observed value, increasing in the noncentrality. A limit the statistic
    cannot reach is zero."""
    tail = (1 - level) / 2

    def solve(target: float) -> float:
        if survival(0.0) >= target:
            return 0.0
        high = 8.0
        while survival(high) < target and high < 1e9:
            high *= 2
        return float(optimize.brentq(lambda c: survival(c) - target, 0.0, high, xtol=1e-12))

    return solve(tail), solve(1 - tail)


def _k_groups(frame: pd.DataFrame, program: dict[str, Any]) -> list[np.ndarray]:
    """The outcome of each exposure level in sorted order of the level; three levels at least."""
    exposure = frame[program["exposure"][0]]
    if _is_number(exposure):
        raise Unproven("the exposure is a number, not a set of groups")
    y = _outcome_numbers(frame, program)
    text = exposure.astype(str).to_numpy()
    levels = sorted(set(text))
    if len(levels) < 3:
        raise Unproven("the exposure shows fewer than three levels")
    return [y[text == level] for level in levels]


def anova(frame: pd.DataFrame, program: dict[str, Any]) -> dict[str, Any]:
    """Eta squared of a one-way analysis of variance, its F test, and limits from the noncentral F
    distribution."""
    groups = _k_groups(frame, program)
    n, k = sum(len(g) for g in groups), len(groups)
    df1, df2 = k - 1, n - k
    if df2 < 1:
        raise Unproven("too few rows for the groups")
    grand = np.concatenate(groups).mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    if ss_within == 0:
        raise Unproven("no group has spread")
    f = (ss_between / df1) / (ss_within / df2)

    def limits(level: float) -> tuple[float, float]:
        low, high = _noncentrality_limits(lambda c: float(stats.ncf.sf(f, df1, df2, c)), level)
        return low / (low + n), high / (high + n)

    low, high = limits(0.95)
    low90, high90 = limits(1 - 2 * program["alpha"])
    return {
        "metric": "eta_squared",
        "value": float(ss_between / (ss_between + ss_within)),
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low90,
        "ci90_high": high90,
        "p_value": float(stats.f.sf(f, df1, df2)),
        "n_used": n,
        "residual_df": df2,
        "min_cell": min(len(g) for g in groups),
    }


def kruskal(frame: pd.DataFrame, program: dict[str, Any]) -> dict[str, Any]:
    """Epsilon squared, the Kruskal-Wallis H with its tie correction over n - 1, and the chi
    square p value. The published interval is a seeded bootstrap this script cannot repeat."""
    groups = _k_groups(frame, program)
    n, k = sum(len(g) for g in groups), len(groups)
    ranks = stats.rankdata(np.concatenate(groups))
    h, start = 0.0, 0
    for g in groups:
        h += ranks[start : start + len(g)].sum() ** 2 / len(g)
        start += len(g)
    h = 12 / (n * (n + 1)) * h - 3 * (n + 1)
    ties = np.unique(ranks, return_counts=True)[1].astype(float)
    correction = 1 - (ties**3 - ties).sum() / (n**3 - n)
    if correction == 0:
        raise Unproven("every value is the same")
    h /= correction
    return {
        "metric": "epsilon_squared",
        "value": float(h / (n - 1)),
        "ci_low": None,
        "ci_high": None,
        "ci90_low": None,
        "ci90_high": None,
        "p_value": float(stats.chi2.sf(h, k - 1)),
        "n_used": n,
        "residual_df": n - k,
        "min_cell": min(len(g) for g in groups),
    }


def chi_square(frame: pd.DataFrame, program: dict[str, Any]) -> dict[str, Any]:
    """Cramer's V of the Pearson statistic of the exposure by outcome table, with limits from the
    noncentral chi square distribution."""
    exposure, outcome = frame[program["exposure"][0]], frame[program["outcome"][0]]
    if _is_number(exposure) or _is_number(outcome):
        raise Unproven("a chi-square table needs a categorical exposure and outcome")
    observed = pd.crosstab(exposure.astype(str), outcome.astype(str)).to_numpy().astype(float)
    if min(observed.shape) < 2:
        raise Unproven("the table has fewer than two levels in a margin")
    n = observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    statistic = float(((observed - expected) ** 2 / expected).sum())
    df = (observed.shape[0] - 1) * (observed.shape[1] - 1)
    k = min(observed.shape) - 1

    def v(ncp: float) -> float:
        return min(1.0, math.sqrt(ncp / (n * k)))

    def survival(ncp: float) -> float:
        return float(
            stats.chi2.sf(statistic, df) if ncp == 0 else stats.ncx2.sf(statistic, df, ncp)
        )

    def limits(level: float) -> tuple[float, float]:
        low, high = _noncentrality_limits(survival, level)
        return v(low), v(high)

    low, high = limits(0.95)
    low90, high90 = limits(1 - 2 * program["alpha"])
    return {
        "metric": "cramers_v",
        "value": v(statistic),
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low90,
        "ci90_high": high90,
        "p_value": float(min(max(stats.chi2.sf(statistic, df), 0.0), 1.0)),
        "n_used": int(n),
        "residual_df": None,
        "min_cell": int(observed.min()),
    }


def fisher_exact(frame: pd.DataFrame, program: dict[str, Any]) -> dict[str, Any]:
    """The log of the conditional maximum likelihood odds ratio of the event in the other level
    against the reference level, the exact conditional interval, and the two-sided exact p value.
    The count of events in the other level, given the margins, follows Fisher's noncentral
    hypergeometric law with the odds ratio as its parameter."""
    text, other = _two_levels(frame, program)
    outcome = frame[program["outcome"][0]]
    event = program.get("event_level")
    seen = set(outcome.astype(str).unique())
    if _is_number(outcome) or event is None or len(seen) != 2 or event not in seen:
        raise Unproven("the outcome does not show exactly two levels including the event level")
    happened = (outcome.astype(str) == event).to_numpy()
    first, second = (text == other).to_numpy(), (text == program["reference_level"]).to_numpy()
    x1, n1 = int(happened[first].sum()), int(first.sum())
    x2, n2 = int(happened[second].sum()), int(second.sum())
    total, events = n1 + n2, x1 + x2
    low_end, high_end = max(0, n1 + events - total), min(n1, events)
    if not low_end < x1 < high_end:
        raise Unproven("the odds ratio is zero or infinite")
    support = np.arange(low_end, high_end + 1)

    def law(log_odds: float):
        return stats.nchypergeom_fisher(total, events, n1, math.exp(log_odds))

    def root(gap: Callable[[float], float]) -> float:
        return float(optimize.brentq(gap, -40.0, 40.0, xtol=1e-13, rtol=1e-14))

    value = root(lambda t: float(law(t).mean()) - x1)

    def limits(level: float) -> tuple[float, float]:
        tail = (1 - level) / 2
        return (
            root(lambda t: float(law(t).sf(x1 - 1)) - tail),
            root(lambda t: float(law(t).cdf(x1)) - tail),
        )

    low, high = limits(0.95)
    low90, high90 = limits(1 - 2 * program["alpha"])
    null = stats.hypergeom.pmf(support, total, events, n1)
    p = float(null[null <= null[x1 - low_end] * (1 + 1e-7)].sum())
    return {
        "metric": "log_odds_ratio",
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low90,
        "ci90_high": high90,
        "p_value": min(p, 1.0),
        "n_used": total,
        "residual_df": None,
        "min_cell": min(x1, n1 - x1, x2, n2 - x2),
    }


FAMILIES: dict[str, Callable[[pd.DataFrame, dict[str, Any]], dict[str, Any]]] = {
    "linear_regression": linear_regression,
    "logistic_regression": logistic_regression,
    "mean_difference": mean_difference,
    "rank_difference": rank_difference,
    "two_proportion": two_proportion,
    "pearson": lambda f, p: _correlation(f, p, "pearson_r"),
    "spearman": lambda f, p: _correlation(f, p, "spearman_rho"),
    "anova": anova,
    "kruskal": kruskal,
    "chi_square": chi_square,
    "fisher_exact": fisher_exact,
}
CLUSTERED_FAMILIES = ("linear_regression", "logistic_regression")
#: Fields a family's published record does not carry in a comparable form.
SKIPPED_FIELDS = {
    "pearson": ("min_cell",),
    "spearman": ("min_cell",),
    "kruskal": ("ci_low", "ci_high", "ci90_low", "ci90_high"),
}


# -- comparison --------------------------------------------------------------------------------


def _units(record: dict[str, Any], family: str, frame: pd.DataFrame, table: pd.DataFrame):
    """The number of the repeated unit of each analysed row when the published result says its
    standard errors are clustered by unit; None otherwise (a saved result without the field has
    HC3 standard errors)."""
    if record.get("se_method") != CLUSTERED:
        return None
    column = (record.get("permutation_units") or {}).get("column")
    if family not in (CLUSTERED_FAMILIES) or column not in table.columns:
        raise Unproven("the published result clusters by a unit this script cannot rebuild")
    codes, _ = pd.factorize(table[column].loc[frame.index])
    missing = codes < 0
    top = int(codes.max()) + 1 if len(codes) else 0
    return np.where(missing, top + np.cumsum(missing) - 1, codes)


def _close(a: float, b: float, rel: float, floor: float) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=floor)


def compare(family: str, published: dict[str, Any], found: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per compared field: both values, the tolerance, and the status."""
    rel = TOLERANCE[family]
    rows = []
    for name in (*NUMERIC_FIELDS, *EXACT_FIELDS):
        if name in SKIPPED_FIELDS.get(family, ()):
            continue
        a, b = published.get(name), found.get(name)
        if name in NUMERIC_FIELDS:
            floor = 0.0 if name == "p_value" else ABSOLUTE_FLOOR
            ok = a is not None and b is not None and _close(float(a), float(b), rel, floor)
            tolerance = {"relative": rel, "absolute": floor}
        else:
            ok = a == b
            tolerance = "exact"
        rows.append(
            {
                "field": name,
                "published": a,
                "recomputed": b,
                "tolerance": tolerance,
                "status": MATCH if ok else MISMATCH,
            }
        )
    return rows


# -- the run -----------------------------------------------------------------------------------


def _primary_source(snapshot: dict[str, Any]) -> dict[str, Any]:
    wanted = (snapshot.get("source_roles") or {}).get("primary")
    for source in snapshot.get("sources") or []:
        if source.get("id") == wanted or (wanted is None and source.get("role") == "primary"):
            return source
    raise Unproven("the snapshot names no primary source")


def _check(name: str, expected: Any, found: Any, note: str = "") -> dict[str, Any]:
    status = UNPROVEN if expected is None else MATCH if expected == found else MISMATCH
    row = {"name": name, "status": status, "stated": expected, "recomputed": found}
    if note:
        row["note"] = note
    return row


def _release_args(plan: dict[str, Any], hypothesis_id: str) -> dict[str, Any]:
    diagnosis = plan.get("design_diagnosis") or {}
    entry = (diagnosis.get("hypotheses") or {}).get(hypothesis_id) or {}
    ids = (entry.get("twin") or {}).get("releases") or []
    release = next(
        (r for r in diagnosis.get("releases") or [] if ids and r.get("id") == ids[0]), None
    )
    if release is None or not release.get("args"):
        raise Unproven(
            f"the plan logs no release with arguments for {hypothesis_id}; the levels of its "
            "categorical columns cannot be rebuilt"
        )
    return release["args"]


def recompute_program(
    program: dict[str, Any],
    record: dict[str, Any] | None,
    plan: dict[str, Any],
    table: pd.DataFrame,
    labels: np.ndarray,
    releases: dict[str, Release | Unproven],
    measures: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The report entry of one program."""
    entry: dict[str, Any] = {
        "experiment_id": program["experiment_id"],
        "hypothesis_id": program["hypothesis_ids"][0],
        "family": program.get("family"),
    }
    try:
        if record is None:
            raise Unproven("the bundle holds no published result for this program")
        published = record.get("estimate")
        if not published:
            raise Unproven("the published result has no estimate to compare")
        if record.get("fallback"):
            raise Unproven("the published result came from a declared fallback family")
        if program.get("type", "analysis") != "analysis":
            raise Unproven("the program is not an analysis")
        if program.get("datasets", ["primary"]) != ["primary"]:
            raise Unproven("the program reads a source other than the primary table")
        if program.get("missing_data", "complete_case") != "complete_case":
            raise Unproven("the program names a missing-data rule other than complete cases")
        family = program.get("family")
        if family not in FAMILIES:
            raise Unproven(f"the family {family} is not covered by this script")
        hid = entry["hypothesis_id"]
        if hid not in releases:
            releases[hid] = _build_release(plan, hid, table, measures)
        release = releases[hid]
        if isinstance(release, Unproven):
            raise release
        frame, program, unseen = analysed_frame(program, table, labels, release)
        entry["dropped_unseen_level"] = unseen
        units = _units(record, family, frame, table)
        found = (
            FAMILIES[family](frame, program)
            if units is None
            else FAMILIES[family](frame, program, units)
        )
        fields = compare(family, published, found)
        # the rows this script's own fit used: a fit may leave out the rows of a covariate level
        # that separates, so the count is the fit's, not the frame's
        used = found.get("n_used", len(frame))
        fields.append(
            {
                "field": "record_n_used",
                "published": record.get("n_used"),
                "recomputed": used,
                "tolerance": "exact",
                "status": MATCH if record.get("n_used") == used else MISMATCH,
            }
        )
        entry["fields"] = fields
        entry["status"] = MATCH if all(f["status"] == MATCH for f in fields) else MISMATCH
    except Unproven as reason:
        entry["status"], entry["reason"] = UNPROVEN, str(reason)
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        # the library's own message may quote a cell, so only the kind of error is kept
        entry["status"] = UNPROVEN
        entry["reason"] = f"the recomputation raised {type(error).__name__}"
    return entry


def _build_release(
    plan: dict[str, Any], hypothesis_id: str, table: pd.DataFrame, measures: dict[str, str]
) -> Release | Unproven:
    try:
        return Release(table, _release_args(plan, hypothesis_id), measures)
    except Unproven as reason:
        return reason


def _findings(plan: dict[str, Any], entries: list[dict[str, Any]]) -> list[str]:
    """What the objects did not state, so a reader could not reproduce the computation from them."""
    found = [
        "The snapshot does not state which strings the file reader treats as no answer; "
        "this script assumes empty cells and a fixed list of tokens (NA, N/A, NaN, null, None).",
        "The snapshot states the split fractions and the digest of the part labels, but not "
        "how the labels are drawn (generator, seed from the file digest, order of the reserve "
        "draw) or how the digest is formed; this script assumes the method it implements.",
        "The plan does not state the levels of a categorical column. They come only from the "
        "logged release (its min_cell and max_levels) and an unstated merge rule: levels held "
        "by fewer than min_cell rows of the rows the release read join one group. A release that "
        "logs a rows argument read only the named parts of the split (never the confirmation "
        "part); one without it read every row of the table.",
        "The plan does not state how a whole-number column of a short range with a nominal or "
        "ordinal measure enters a model. The release calls it numeric; the analysis reads it as "
        "a category, one dummy column for each level but the first, except an ordinal column "
        "that is only a covariate, or the outcome of a family that fits a number, which enters "
        "as one number. This script applies the same "
        f"rule, a range under {CODED_RANGE}, to the values of the rows the release read.",
    ]
    families = {e.get("family") for e in entries}
    if "linear_regression" in families:
        found.append(
            "The bundle does not state the standard error of a linear coefficient; this script "
            "assumes HC3 with a t reference on the residual degrees of freedom, or, when the "
            "published result names se_method cluster_cr1, standard errors clustered by its unit "
            "column with the CR1 factor and a t reference on the units less one. Another "
            "variant would show as a mismatch of the interval and the p value only."
        )
    if "rank_difference" in families:
        found.append(
            "The bundle names the metric a12_minus_half but not how its interval is built; this "
            "script uses the Hanley and McNeil standard error."
        )
    if "kruskal" in families:
        found.append(
            "The interval of epsilon squared is a seeded bootstrap; this script cannot repeat its "
            "draws, so it compares the estimate, the p value and the counts but not the interval."
        )
    if any("transform" in (e.get("reason") or "") for e in entries):
        found.append(
            "A transform needs a released minimum or maximum (reverse); the plan does not state it."
        )
    return found


class Recomputation:
    """The raw file read, cleaned and split once; ``program`` then recomputes one program of the
    plan against a published result. ``checks`` holds the input checks (the file, its rows and the
    split). ``Unproven`` when no program can be tried."""

    def __init__(self, csv: Path, snapshot: dict, plan: dict, lock: dict) -> None:
        self.plan = plan
        self.checks: list[dict[str, Any]] = []
        source = _primary_source(snapshot)
        stated_sha = source.get("sha256")
        if not stated_sha:
            raise Unproven("the snapshot states no digest of the file, which seeds the split")
        self.checks.append(_check("file_sha256", stated_sha, file_sha256(csv)))
        raw = read_table(csv)
        self.checks.append(_check("file_rows", source.get("rows"), len(raw)))
        recipe = snapshot.get("cleaning_recipe") or {}
        self.table = clean(
            raw, recipe, [c for c in snapshot.get("data_checks") or [] if "origin" in c]
        )
        if "rows" in recipe:
            self.checks.append(_check("rows_after_cleaning", recipe["rows"], len(self.table)))
        fractions = (snapshot.get("split") or {}).get("fractions")
        if not fractions:
            raise Unproven("the snapshot states no split fractions")
        self.labels = part_labels(
            len(self.table),
            str(stated_sha),
            fractions,
            _units_of(self.table, _snapshot_unit(snapshot.get("split") or {})),
            self.table,
            (snapshot.get("split") or {}).get("outcomes") or (),
            (snapshot.get("split") or {}).get("copy_rule"),
        )
        digest = labels_digest(self.labels)
        self.checks.append(_check("split_digest", lock.get("split_digest"), digest))
        parts = (snapshot.get("split") or {}).get("parts") or {}
        for part, code in (
            ("confirmation", CONFIRMATION),
            ("exploration", EXPLORATION),
            ("reserve", RESERVE),
        ):
            if part in parts:
                self.checks.append(
                    _check(f"rows_in_{part}", parts[part], int((self.labels == code).sum()))
                )
        self.releases: dict[str, Release | Unproven] = {}
        self.measures = {d["column"]: d.get("measure") for d in snapshot.get("dictionary") or []}

    def program(self, program: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
        return recompute_program(
            program, record, self.plan, self.table, self.labels, self.releases, self.measures
        )

    def failed_checks(self) -> list[str]:
        """The names of the input checks that found another value than the object states. A check
        whose object states nothing to compare is not among them."""
        return [c["name"] for c in self.checks if c["status"] == MISMATCH]


def run(csv: Path, snapshot: dict, plan: dict, lock: dict, bundle: dict) -> dict[str, Any]:
    """The report of one recomputation. Raises ``Unproven`` only when no program can be tried."""
    recomputation = Recomputation(csv, snapshot, plan, lock)
    checks = recomputation.checks
    published = bundle.get("confirmatory_results") or []
    records = {r.get("experiment_id"): r for r in published}
    times = Counter(r.get("experiment_id") for r in published)
    programs = [h["program"] for h in plan.get("hypotheses") or []]
    # two results for one program cannot both be the one the lock sealed; neither is checked
    entries = [
        {
            "experiment_id": p["experiment_id"],
            "hypothesis_id": records[p["experiment_id"]].get("hypothesis_id"),
            "family": p.get("family"),
            "status": UNPROVEN,
            "reason": f"the bundle publishes {times[p['experiment_id']]} results for this program",
        }
        if times[p["experiment_id"]] > 1
        else recomputation.program(p, records.get(p["experiment_id"]))
        for p in programs
    ]
    planned = {p["experiment_id"] for p in programs}
    entries += [
        {
            "experiment_id": eid,
            "hypothesis_id": r.get("hypothesis_id"),
            "family": None,
            "status": UNPROVEN,
            "reason": "the bundle publishes a confirmatory result the plan lacks",
        }
        for eid, r in records.items()
        if eid not in planned
    ]
    counts = {s: sum(e["status"] == s for e in entries) for s in (MATCH, MISMATCH, UNPROVEN)}
    ok = (
        bool(entries)
        and counts[MATCH] == len(entries)
        and all(c["status"] == MATCH for c in checks)
    )
    return {
        "ok": ok,
        "summary": counts,
        "checks": checks,
        "programs": entries,
        "findings": _findings(plan, entries),
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for flag in ("csv", "snapshot", "plan", "lock", "bundle", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args(argv)
    loaded = {
        name: json.loads(getattr(args, name).read_text(encoding="utf-8"))
        for name in ("snapshot", "plan", "lock", "bundle")
    }
    try:
        report = run(args.csv, **loaded)
    except Unproven as reason:
        report = {
            "ok": False,
            "summary": {},
            "checks": [],
            "programs": [],
            "findings": [str(reason)],
            "libraries": {},
        }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    for check in report["checks"]:
        print(f"check {check['name']}: {check['status']}")
    for entry in report["programs"]:
        print(
            f"{entry['experiment_id']} ({entry.get('family')}): {entry['status']}"
            + (f" - {entry['reason']}" if entry.get("reason") else "")
        )
    for line in report["findings"]:
        print(f"finding: {line}")
    print("OK" if report["ok"] else "NOT OK")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
