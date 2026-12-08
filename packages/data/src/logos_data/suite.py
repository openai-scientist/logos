"""Check suite 1.1. Every check has an id and a version (``findings.CHECKS``), records its
parameters and seed in each finding, and leaves each finding's status ``unknown``: whether it is an
error or a signal is for someone to say.

The checks moved from the tables package are run as they were, over the measured columns with no
outcome among them; this module only turns what they return into findings. New checks: words that
stand for a missing value, exact duplicate rows, ranges of very different size, and, through the
seal's gate, whether the file is sorted by the outcome. After the seal, with an outcome: its
profile (the share of each class) and its relation with each other column against a noise bar
from shuffles; and the leakage check (``_leakage``): for every other column, mostly missing ones
too, whether holding a value at all goes with the outcome, and how well its values separate the
outcome, each with an effect size beside its p value. Suite 1.1 adds detectors wrapped from
libraries (``detectors``): rows far from the rest (MCD, isolation forest), change points along
the row order (PELT) and careless answers to a block of questions (longstring, IRV, Mahalanobis).
Every read of the outcome passes ``SealGate``, which refuses before a seal and otherwise gives the
exploration rows only and records a ``Look``.

A check that raises is recorded as skipped with the name of the error, never silently dropped."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from logos_data import detectors, leads, structured_text
from logos_data.cross_rules import cross_rule_candidates
from logos_data.fdr import benjamini_hochberg
from logos_data.findings import CLEAR, from_found, make, skipped
from logos_data.masks import MISSING_WORDS
from logos_data.numeric_anomalies import NINES, extreme_values, suspect_codes
from logos_data.objects import DatasetVersion, Finding
from logos_data.params import Params, screening_args, screening_table
from logos_data.profile import Profile, View, declared_mask
from logos_data.screening import cells, completeness, distribution, structure
from logos_data.seal import NotSealed, SealGate, rows_digest, seed_of

_NEGATIVE_CODE = re.compile(r"^(1|9+)$")
ZERO_AT_END = "zero_at_end"
LEVELS = "levels"  # under ``counts``: the rows of each level
SHARES = "shares"  # under ``statistics``: the share of each level
#: Passed as ``min_cell`` to the moved functions that withhold small counts: none is withheld
NO_SUPPRESSION = 1
NOT_SEALED = "not_sealed"
NO_OUTCOME = "no_outcome"
CHECK_FAILED = "check_failed"


def _guarded(check: str, run: Callable[[], list[Finding]]) -> list[Finding]:
    try:
        return run()
    except NotSealed:
        return [skipped(check, [], NOT_SEALED)]
    except detectors.NotApplicable as reason:
        return [skipped(check, [], str(reason))]
    except Exception as error:  # the message may quote a cell: only the error's name is kept
        return [skipped(check, [], f"{CHECK_FAILED}:{type(error).__name__}")]


# ---- checks over the measured columns, no outcome ------------------------------------------------


def _moved(view: View, groupings: list[str], p: Params, based_on: list[str]) -> list[Finding]:
    args = screening_args(p, view.numeric, view.of("datetime"), groupings)
    table = screening_table(view.typed, view.raw, view.numeric, view.categorical, args)
    extra = [g for g in groupings if g not in table.frame.columns]
    if extra:
        table = replace(table, frame=pd.concat([table.frame, view.typed[extra]], axis=1))
    found: list[Finding] = []
    try:
        single = replace(table, shapes=distribution.shapes(table))
    except Exception as error:
        single = table
        found.append(skipped("zero_inflation", [], f"{CHECK_FAILED}:{type(error).__name__}"))
    runs: list[tuple[str, Callable, object, tuple[str, ...]]] = [
        ("co_missing", completeness.co_missing, table, ("co_missing_jaccard",)),
        ("little_mcar", completeness.little_mcar, table, ("mcar_alpha", "little_max_columns")),
        ("floor_ceiling", distribution.floor_ceiling, single, ("floor_ceiling_share",)),
        ("zero_inflation", distribution.zero_inflation, single, ("zero_share_min",)),
        ("rounding", distribution.rounding, single, ("rounding_whipple",)),
        ("rare_event", distribution.rare_event, single, ("rare_event_share",)),
        ("sparse_levels", distribution.sparse_levels, single, ("sparse_level_rows",)),
        ("mixed_types", cells.mixed_types, single, ("mixed_type_min_share",)),
        ("linear_combination", structure.linear_combination, table, ("linear_vif",)),
        ("cluster_icc", structure.cluster_icc, table, ("cluster_icc_min", "cluster_min_units")),
    ]
    for check, run, view_table, names in runs:
        params = {n: getattr(p, n) for n in ("min_cell", *names)}
        found += _guarded(
            check,
            lambda r=run, t=view_table, c=check, q=params: from_found(
                c, r(t), params=q, based_on=based_on
            ),
        )
    return found


def _zero_heavy(numbers: pd.Series, p: Params) -> bool:
    filled = numbers.dropna()
    return len(filled) > 0 and float((filled == 0).mean()) >= p.zero_share_min


def _end_codes(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """Codes at an end of a numeric column: the moved ``suspect_codes``, and a run of nines above
    the rest (or a -1 or a negative run of nines below it) at any share of the rows, at least
    ``end_code_gap_steps`` steps of the column's own grid from the next value. A zero is left to
    the zero checks when zeros are common: zeros that mean "none" are values, not missing. A rare
    zero below the rest is ``zero_at_end``: a real zero or a value not taken, for someone to say."""
    numeric = view.numeric
    params = {"min_cell": p.min_cell, "end_code_gap_steps": p.end_code_gap_steps}
    seen: set[tuple[str, float]] = set()
    found: list[Finding] = []
    for item in suspect_codes(view.typed, numeric, view.declared, NO_SUPPRESSION, p=p):
        value = -item["value"] if item["negative"] else item["value"]
        if value == 0 and _zero_heavy(view.typed[item["column"]], p):
            continue
        seen.add((item["column"], float(value)))
        rows = int((view.typed[item["column"]] == value).sum())
        found.append(
            make(
                "end_codes",
                ZERO_AT_END if value == 0 else "end_code",
                [item["column"]],
                counts={"n_rows": rows},
                statistics={"value": value, "source": "suspect_codes"},
                params=params,
                based_on=based_on,
            )
        )
    for column in numeric:
        numbers = view.typed[column].dropna()
        distinct = np.sort(numbers.unique())
        if len(distinct) < 3:
            continue
        for value, rest in ((distinct[-1], distinct[:-1]), (distinct[0], distinct[1:])):
            if (column, float(value)) in seen or not float(value).is_integer():
                continue
            text = str(int(abs(value)))
            coded = NINES.match(text) if value > 0 else value < 0 and _NEGATIVE_CODE.match(text)
            if not coded or (value < 0 and (rest < 0).any()):
                continue
            step = float(np.median(np.diff(rest))) if len(rest) > 1 else 0.0
            nearest = rest[-1] if value > 0 else rest[0]
            rows = int((numbers == value).sum())
            if step <= 0 or abs(value - nearest) < p.end_code_gap_steps * step or rows < p.min_cell:
                continue
            found.append(
                make(
                    "end_codes",
                    "end_code",
                    [column],
                    counts={"n_rows": rows, "n_filled": len(numbers)},
                    statistics={"value": float(value), "source": "end_sentinel"},
                    params=params,
                    based_on=based_on,
                )
            )
    return found


def _extremes(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    params = {"outlier_distance": p.outlier_distance, "skew_max": p.skew_max}
    found = extreme_values(
        view.typed,
        view.numeric,
        view.declared,
        p.outlier_distance,
        p.skew_max,
        NO_SUPPRESSION,
        p.max_columns,
        p.ordinal_max_levels,
        p=p,
    )
    return [
        make(
            "extreme_values",
            "extreme_values",
            [item["column"]],
            counts={"n_beyond": item["n_beyond"]},
            statistics={k: item[k] for k in ("skew", "negative", "lopsided")},
            params=params,
            based_on=based_on,
        )
        for item in found
    ]


def _cross_rules(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    params = {"min_rows": p.cross_min_rows, "violation_max": p.cross_violation_max}
    found = cross_rule_candidates(
        view.typed,
        anchors=view.features,
        mask_only=[],
        dates=view.of("datetime"),
        numeric=view.numeric,
        categorical=view.categorical,
        years=[],
        unit_groups={},
        min_cell=p.min_cell,
        min_rows=p.cross_min_rows,
        violation_max=p.cross_violation_max,
        gate_violation_max=p.cross_gate_violation_max,
        conditional_violation_max=p.cross_conditional_violation_max,
        conditional_outside_max=p.cross_conditional_outside_max,
        sum_tolerance=p.cross_sum_tolerance,
        start_age=p.cross_start_age,
        max_per_family=p.cross_max_per_family,
        ordinal_max_levels=p.ordinal_max_levels,
        order_min_rank_r=p.cross_order_min_rank_r,
        p=p,
    )
    return [
        make(
            "cross_rules",
            "cross_rule",
            list(item["columns"]),
            counts={"n_rows": item["rows"], "n_violations": item["violations"]},
            statistics={"family": item["family"], "params": item.get("params", {})},
            params=params,
            based_on=based_on,
        )
        for item in found
    ]


def _missing_words(view: View, based_on: list[str]) -> list[Finding]:
    """Each column holding cells that stand for a missing value, with the rows of each. A column
    whose source declares its missing codes is read for those codes (``basis`` ``declared``); any
    other text column for the words of ``MISSING_WORDS`` (``basis`` ``fallback``)."""
    found: list[Finding] = []
    for column in view.features:
        cells = view.raw[column]
        declared = view.declared.get(column, [])
        if declared:
            text = cells.astype("string").str.strip()
            hits = pd.Series({c: int(declared_mask(cells, [c]).sum()) for c in declared})
            hits = hits[hits > 0]
            basis, words = "declared", list(declared)
        elif pd.api.types.is_string_dtype(cells) or cells.dtype == object:
            text = cells.astype("string").str.strip()
            hits = text[text.str.lower().isin(MISSING_WORDS)].value_counts()
            basis, words = "fallback", list(MISSING_WORDS)
        else:
            continue
        if hits.empty:
            continue
        levels = {str(word): int(n) for word, n in hits.items()}
        found.append(
            make(
                "missing_words",
                "missing_word",
                [column],
                counts={"n_rows": int(text.notna().sum()), LEVELS: levels},
                statistics={"words": sorted(levels), "basis": basis},
                params={"words": words, "basis": basis},
                based_on=based_on,
            )
        )
    return found


def _exact_duplicates(view: View, based_on: list[str]) -> list[Finding]:
    columns = view.features
    copies = int(view.raw[columns].duplicated().sum())
    kind = "exact_duplicates" if copies else CLEAR
    return [
        make(
            "exact_duplicates",
            kind,
            columns,
            counts={"n_rows": len(view.raw), "n_duplicates": copies},
            based_on=based_on,
        )
    ]


def _scale_spread(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    """The largest and the smallest range of the numeric measured columns; a finding when the
    largest is at least ``scale_ratio_min`` times the smallest."""
    ranges = {}
    for column in view.numeric:
        numbers = view.typed[column].dropna()
        spread = float(numbers.max() - numbers.min()) if len(numbers) else 0.0
        if spread > 0:
            ranges[column] = spread
    if len(ranges) < 2:
        return []
    widest = max(ranges, key=ranges.__getitem__)
    narrowest = min(ranges, key=ranges.__getitem__)
    ratio = ranges[widest] / ranges[narrowest]
    kind = "scale_spread" if ratio >= p.scale_ratio_min else CLEAR
    return [
        make(
            "scale_spread",
            kind,
            [widest, narrowest],
            statistics={
                "largest_range": round(ranges[widest], 6),
                "smallest_range": round(ranges[narrowest], 6),
                "ratio": round(ratio, 6),
            },
            params={"scale_ratio_min": p.scale_ratio_min},
            based_on=based_on,
        )
    ]


# ---- wrapped detectors (suite 1.1) --------------------------------------------------------------


def _flagged(
    check: str, kind: str, found: detectors.Flagged, params: dict, seed: int | None, based_on
) -> Finding:
    n = len(found.positions)
    return make(
        check,
        kind if n else CLEAR,
        found.columns,
        counts={"n_rows": found.used_rows, "n_flagged": n},
        statistics={**found.statistics, "rows_digest": rows_digest(found.positions)},
        params=params,
        seed=seed,
        based_on=based_on,
    )


def _multivariate(view: View, p: Params, seed: int, based_on: list[str]) -> list[Finding]:
    columns = detectors.outlier_columns(view.typed, view.numeric, p.max_columns, p=p)
    mcd = detectors.mcd_outliers(view.typed, columns, seed=seed, alpha=p.outlier_alpha, p=p)
    return [
        _flagged("mcd", "multivariate_outlier", mcd, {"alpha": p.outlier_alpha}, seed, based_on)
    ]


def _isolation(view: View, p: Params, seed: int, based_on: list[str]) -> list[Finding]:
    columns = detectors.outlier_columns(view.typed, view.numeric, p.max_columns, p=p)
    found = detectors.isolation_outliers(
        view.typed, columns, seed=seed, score_max=p.isolation_score_max, p=p
    )
    params = {"score_max": p.isolation_score_max}
    return [_flagged("isolation_forest", "multivariate_outlier", found, params, seed, based_on)]


def _change_points(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    columns = detectors.outlier_columns(view.typed, view.numeric, p.max_columns, p=p)
    if not columns:
        raise detectors.NotApplicable("too_few_columns")
    found: list[Finding] = []
    params = {"penalty_per_log_n": p.change_penalty}
    for column in columns:
        try:
            breaks = detectors.change_points(
                view.typed[column], penalty_per_log_n=p.change_penalty, p=p
            )
        except detectors.NotApplicable as reason:
            found.append(skipped("change_points", [column], str(reason), params=params))
            continue
        n = len(view.typed)
        found.append(
            make(
                "change_points",
                "change_point" if breaks else CLEAR,
                [column],
                counts={"n_rows": n, "n_breaks": len(breaks)},
                statistics={
                    "at_share_of_rows": [round(b / n, 4) for b in breaks[: p.max_change_breaks]]
                },
                params=params,
                based_on=based_on,
            )
        )
    return found


def _careless(view: View, p: Params, based_on: list[str]) -> list[Finding]:
    items = detectors.item_block(view.typed, view.numeric, p=p)
    found = detectors.careless(
        view.typed,
        items,
        longstring_share=p.longstring_share,
        irv_max=p.irv_max,
        alpha=p.careless_alpha,
        p=p,
    )
    params = {
        "longstring_share": p.longstring_share,
        "irv_max": p.irv_max,
        "alpha": p.careless_alpha,
    }
    return [
        _flagged("careless", f"careless_{index}", flagged, params, None, based_on)
        for index, flagged in found.items()
    ]


# ---- checks that read the outcome, through the gate ---------------------------------------------


def _outcome_values(view: View, rows: pd.DataFrame, max_classes: int) -> tuple[pd.Series, bool]:
    """The outcome's cells on ``rows`` and whether they are read as numbers: numbers with
    decimals or with more than ``max_classes`` whole values. Fewer whole values are classes. The
    cells are those of the typed view: a declared missing code is empty, never a class."""
    cells = view.typed.loc[rows.index, view.outcome]
    numbers = pd.to_numeric(cells, errors="coerce")
    filled = numbers.dropna()
    whole = bool((filled == np.round(filled)).all())
    many = filled.nunique() > (max_classes if whole else 2)
    if numbers.notna().sum() == cells.notna().sum() and many:
        return numbers.astype(float), True
    if cells.dtype == object or pd.api.types.is_string_dtype(cells):
        text = cells.astype("string").str.strip()
        return text.where(text != ""), False
    return cells.map(lambda v: v if pd.isna(v) else _level(v)), False


def _level(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _part(gate: SealGate) -> str:
    # no seal (the Workspace went without one) or the seal ``none``: every row was read
    return "all" if gate.seal is None or gate.seal.method == "none" else "exploration"


def _order_strength(position: np.ndarray, values: np.ndarray, numeric: bool) -> float:
    """The rank correlation of the row position with a numeric outcome, or the correlation ratio
    of the row position across the classes of a categorical one (which does not depend on how
    the classes are coded)."""
    if numeric:
        return abs(float(stats.spearmanr(position, values)[0]))
    groups = pd.Series(position).groupby(values)
    total = float(((position - position.mean()) ** 2).sum())
    between = float((groups.size() * (groups.mean() - position.mean()) ** 2).sum())
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def _sorted_by_outcome(
    view: View, gate: SealGate, p: Params, seed: int, based_on: list[str]
) -> list[Finding]:
    """Whether the row order follows the outcome on the exploration rows: the strength of the
    relation (``_order_strength``) against the same strength with the outcome shuffled over the
    rows (``scipy.stats.permutation_test``, ``p.permutations`` shuffles, seeded); it is a finding
    when the p-value is below ``p.order_alpha``."""
    rows = gate.exploration("sorted_by_outcome", [view.outcome])
    values, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    held = values.notna().to_numpy()
    position = np.arange(len(rows), dtype=float)[held]
    kept = values[held].to_numpy(dtype=float) if numeric else values[held].astype(str).to_numpy()
    name = "spearman_row_vs_outcome" if numeric else "eta_row_vs_outcome"
    strength = _order_strength(position, kept, numeric)
    test = stats.permutation_test(
        (kept,),
        lambda shuffled: _order_strength(position, shuffled, numeric),
        permutation_type="pairings",
        n_resamples=p.permutations,
        alternative="greater",
        random_state=seed,
    )
    chance = float(test.pvalue)
    kind = "sorted_by_outcome" if chance < p.order_alpha else CLEAR
    return [
        make(
            "sorted_by_outcome",
            kind,
            [view.outcome],
            counts={"n_rows": int(held.sum())},
            statistics={"name": name, "value": round(strength, 6), "p_value": round(chance, 6)},
            params={"order_alpha": p.order_alpha, "permutations": p.permutations},
            seed=seed,
            part=_part(gate),
            reads_outcome=True,
            based_on=based_on,
        )
    ]


def _outcome_profile(
    view: View, gate: SealGate, positive: str | None, p: Params, based_on: list[str]
) -> list[Finding]:
    rows = gate.exploration("outcome_profile", [view.outcome])
    values, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    filled = values.dropna()
    if numeric:
        q = filled.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).round(6).tolist()
        statistics = {"quantiles_0_25_50_75_100": q, "mean": round(float(filled.mean()), 6)}
        counts = {"n_rows": len(rows), "n_filled": len(filled)}
    else:
        tally = filled.astype(str).value_counts()
        levels = {str(k): int(v) for k, v in sorted(tally.items())}
        shares = {k: round(v / len(filled), 6) for k, v in levels.items()}
        counts = {"n_rows": len(rows), "n_filled": len(filled), LEVELS: levels}
        statistics = {SHARES: shares, "classes": len(levels), "positive": positive}
        if positive is not None:
            statistics["positive_share"] = shares.get(positive)
    return [
        make(
            "outcome_profile",
            "outcome_profile",
            [view.outcome],
            counts=counts,
            statistics=statistics,
            part=_part(gate),
            reads_outcome=True,
            based_on=based_on,
        )
    ]


def _outcome_relation(
    view: View, gate: SealGate, p: Params, seed: int, based_on: list[str]
) -> list[Finding]:
    measured = [*view.numeric, *view.categorical]
    candidates = measured[: p.max_candidates]
    # the columns past the cap are named, never dropped in silence (the coverage card lists them)
    capped = [{"column": c, "reason": "over_max_candidates"} for c in measured[p.max_candidates :]]
    rows = gate.exploration("outcome_relation", [view.outcome, *candidates], len(candidates))
    target, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    cells = [(c, view.typed.loc[rows.index, c], c in view.numeric) for c in candidates]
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
    )
    bar = answer["noise_bar"]["p_value"]
    params = {"permutations": p.permutations, "level": p.noise_level, "candidates": len(cells)}
    common = {"params": params, "seed": seed, "part": _part(gate), "reads_outcome": True}
    found: list[Finding] = []
    above = [t for t in answer["tests"] if bar is not None and t["p_value"] < bar]
    for test in sorted(above, key=lambda t: (t["p_value"], t["column"])):
        found.append(
            make(
                "outcome_relation",
                "outcome_association",
                [test["column"], view.outcome],
                counts={"n_rows": test["n"]},
                statistics={
                    "p_value": test["p_value"],
                    "noise_bar": bar,
                    "label": "hypothesis, not tested",
                },
                based_on=based_on,
                **common,
            )
        )
    found.append(
        make(
            "outcome_relation",
            "noise_reference",
            [view.outcome],
            counts={"n_tested": len(answer["tests"]), "n_above_noise": len(above)},
            statistics={"noise_bar": bar, "skipped": [*answer["skipped"], *capped]},
            based_on=based_on,
            **common,
        )
    )
    return found


# ---- leakage ------------------------------------------------------------------------------------


def separation(test: dict) -> float:
    """An effect size on one scale from 0 (none) to 1: twice the distance of an AUC from one
    half, or the size of Cramér's V, epsilon squared or Spearman's rho."""
    value = float(test["value"])
    return 2 * abs(value - 0.5) if test["effect"] == "auc" else abs(value)


def strengths(findings: list[Finding]) -> dict[str, float]:
    """The largest effect size the leakage check found for each column it tested."""
    out: dict[str, float] = {}
    for f in findings:
        if f.kind != "leakage_reference":
            continue
        for column, entry in f.statistics.get("columns", {}).items():
            tests = [entry[t] for t in ("missing", "values") if t in entry]
            out[column] = max([separation(t) for t in tests] or [0.0])
    return out


def _effect(name: str, value: float, p_value: float, n: int) -> dict:
    return {"effect": name, "value": round(float(value), 6), "p_value": float(p_value), "n": n}


def _auc(score: np.ndarray, groups: np.ndarray) -> dict | None:
    """The area under the ROC curve of ``score`` for the ``True`` group (Mann-Whitney U over the
    product of the group sizes), with the test's two-sided p value."""
    high, low = score[groups], score[~groups]
    if len(high) == 0 or len(low) == 0 or np.unique(score).size < 2:
        return None
    u, p_value = stats.mannwhitneyu(high, low, alternative="two-sided")
    return _effect("auc", u / (len(high) * len(low)), p_value, len(score))


def _cramers_v(a: pd.Series, b: pd.Series) -> dict | None:
    """Cramér's V of two sets of classes, with the chi-square test's p value."""
    table = pd.crosstab(a, b)
    if min(table.shape) < 2:
        return None
    chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
    n = int(table.to_numpy().sum())
    return _effect("cramers_v", np.sqrt(chi2 / (n * (min(table.shape) - 1))), p_value, n)


def _epsilon_squared(values: pd.Series, groups: pd.Series) -> dict | None:
    """Epsilon squared of numbers across groups, with the Kruskal-Wallis test's p value."""
    parts = [v.to_numpy(dtype=float) for _, v in values.groupby(groups.to_numpy()) if len(v)]
    if len(parts) < 2 or values.nunique() < 2:
        return None
    h, p_value = stats.kruskal(*parts)
    n = len(values)
    return _effect("epsilon_squared", (h - len(parts) + 1) / (n - len(parts)), p_value, n)


def _spearman(x: pd.Series, y: pd.Series) -> dict | None:
    if x.nunique() < 2 or y.nunique() < 2:
        return None
    rho, p_value = stats.spearmanr(x, y)
    return _effect("spearman_rho", rho, p_value, len(x))


def _separation(x: pd.Series, is_number: bool, y: pd.Series, kind: str, positive: str | None):
    """How well ``x`` separates the outcome ``y`` (both on the same rows, filled)."""
    if kind == "binary":
        if is_number:
            return _auc(x.to_numpy(dtype=float), (y == positive).to_numpy())
        return _cramers_v(x.astype(str), y)
    if kind == "classes":
        if is_number:
            return _epsilon_squared(x.astype(float), y)
        return _cramers_v(x.astype(str), y)
    if is_number:
        return _spearman(x.astype(float), y)
    return _epsilon_squared(y, x.astype(str))


def _leakage(
    view: View, gate: SealGate, positive: str | None, p: Params, based_on: list[str]
) -> list[Finding]:
    """Leakage, on the exploration rows: for every column but the outcome, mostly missing ones
    too, two tests. ``missing``: whether the column holds a value at all goes with the outcome (a
    column filled only after the event is missing on the other rows). ``values``: how well its
    values separate the outcome where it holds one. Each test gives an effect size (the AUC for a
    two-class outcome, else Cramér's V, epsilon squared or Spearman's rho) and its p value; the
    Benjamini-Hochberg procedure over every test at ``p.leakage_q`` names the columns found,
    each a ``leakage_signal``. ``leakage_reference`` holds every column's tests."""
    candidates = [str(c) for c in view.typed.columns if c != view.outcome]
    rows = gate.exploration("leakage", [view.outcome, *candidates], 2 * max(1, len(candidates)))
    target, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    held = target.notna()
    y = target[held]
    classes = sorted(y.astype(str).unique())
    if numeric:
        kind, pos = "numeric", None
    elif len(classes) == 2:
        kind = "binary"
        pos = str(positive) if positive is not None and str(positive) in classes else classes[-1]
        y = y.astype(str)
    else:
        kind, pos = "classes", None
        y = y.astype(str)
    tests: dict[str, dict] = {}
    skipped_: list[dict] = []
    for name in candidates:
        cells = view.typed.loc[rows.index, name][held]
        missing = cells.isna()
        entry: dict = {"n_missing": int(missing.sum())}
        if 0 < missing.sum() < len(cells):
            if kind == "binary":
                entry["missing"] = _auc(missing.to_numpy(dtype=float), (y == pos).to_numpy())
            elif kind == "numeric":
                entry["missing"] = _auc(y.to_numpy(dtype=float), missing.to_numpy())
            else:
                entry["missing"] = _cramers_v(missing, y)
        filled = ~missing
        is_number = name in view.numeric
        if name not in view.numeric and name not in view.categorical:
            entry["values_skipped"] = view.roles.get(name, "unknown")
        elif filled.sum() < p.min_cell:
            entry["values_skipped"] = "too_few_rows"
        else:
            entry["values"] = _separation(cells[filled], is_number, y[filled], kind, pos)
            if entry["values"] is None:
                entry["values_skipped"] = "no_variation"
        entry = {k: v for k, v in entry.items() if v is not None}
        if "missing" in entry or "values" in entry:
            tests[name] = entry
        else:
            skipped_.append({"column": name, "reason": entry.get("values_skipped", "constant")})
    family = [(c, t) for c in tests for t in ("missing", "values") if t in tests[c]]
    adjusted = benjamini_hochberg([tests[c][t]["p_value"] for c, t in family])
    for (c, t), a in zip(family, adjusted, strict=True):
        tests[c][t]["p_adjusted"] = a
    common = {
        "params": {"q": p.leakage_q, "outcome_kind": kind, "tests": len(family)},
        "part": _part(gate),
        "reads_outcome": True,
        "based_on": based_on,
    }
    found = [
        make(
            "leakage",
            "leakage_signal",
            [c, view.outcome],
            counts={"n_rows": int(len(y)), "n_missing": tests[c]["n_missing"]},
            statistics={t: tests[c][t] for t in ("missing", "values") if t in tests[c]},
            **common,
        )
        for c in sorted(tests)
        if any(
            tests[c].get(t, {}).get("p_adjusted", 1.0) <= p.leakage_q for t in ("missing", "values")
        )
    ]
    found.append(
        make(
            "leakage",
            "leakage_reference",
            [view.outcome],
            counts={"n_tested": len(tests), "n_found": len(found)},
            statistics={"columns": tests, "skipped": skipped_},
            **common,
        )
    )
    return found


# ---- the suite ----------------------------------------------------------------------------------


def run(
    profile: Profile,
    version: DatasetVersion,
    gate: SealGate,
    *,
    positive: str | None = None,
    p: Params | None = None,
) -> list[Finding]:
    """Every check of the suite over the table of ``version``, after its profile. The outcome
    checks run only when the profile names an outcome; without a seal they are recorded as
    skipped (``not_sealed``)."""
    p = p or Params()
    view = profile.view
    based_on = [version.id]

    groupings = list(profile.units)
    found: list[Finding] = list(profile.findings)
    found += _moved(view, groupings, p, based_on)
    found += _guarded("end_codes", lambda: _end_codes(view, p, based_on))
    found += _guarded("extreme_values", lambda: _extremes(view, p, based_on))
    found += _guarded("cross_rules", lambda: _cross_rules(view, p, based_on))
    found += _guarded("missing_words", lambda: _missing_words(view, based_on))
    found += _guarded("exact_duplicates", lambda: _exact_duplicates(view, based_on))
    found += _guarded("scale_spread", lambda: _scale_spread(view, p, based_on))
    found += _guarded(
        "structured_text",
        lambda: structured_text.candidates(view.raw, view.features, p, based_on),
    )
    seed = seed_of(version.raw_sha256)
    found += _guarded("mcd", lambda: _multivariate(view, p, seed, based_on))
    found += _guarded("isolation_forest", lambda: _isolation(view, p, seed, based_on))
    found += _guarded("change_points", lambda: _change_points(view, p, based_on))
    found += _guarded("careless", lambda: _careless(view, p, based_on))
    if view.outcome is None:
        found += [skipped(c, [], NO_OUTCOME) for c in OUTCOME_CHECKS]
    else:
        sealed = based_on + ([gate.seal.id] if gate.seal is not None else [])
        seed = gate.seal.seed if gate.seal is not None else 0
        found += _guarded(
            "sorted_by_outcome", lambda: _sorted_by_outcome(view, gate, p, seed, sealed)
        )
        found += _guarded(
            "outcome_profile", lambda: _outcome_profile(view, gate, positive, p, sealed)
        )
        found += _guarded(
            "outcome_relation", lambda: _outcome_relation(view, gate, p, seed, sealed)
        )
        found += _guarded("leakage", lambda: _leakage(view, gate, positive, p, sealed))
        # the relations to the outcome in the order of their effect size, the largest first
        size = strengths(found)
        related = [f for f in found if f.kind == "outcome_association"]
        related.sort(key=lambda f: -size.get(f.columns[0], 0.0))
        place = iter(related)
        found = [next(place) if f.kind == "outcome_association" else f for f in found]
    # a skip written by the guard carries no data version yet: it is one of this table's
    return [
        f if f.based_on else Finding(**{**f.model_dump(exclude={"id"}), "based_on": based_on})
        for f in found
    ]


OUTCOME_CHECKS = ("sorted_by_outcome", "outcome_profile", "outcome_relation", "leakage")
