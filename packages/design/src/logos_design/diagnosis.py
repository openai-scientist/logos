"""The power step: what a design can detect before it runs (MIDA diagnosands, Blair et al. 2019).

Two sources, neither shows the relation the design tests:

- ``analytic``: a comparison of groups or a description, from counts and spreads alone (the
  ``Aggregates`` of ``fill``); the standard error of the main estimate is the expected half-width
  of the 95% interval divided by z.
- ``sealed_rehearsal``: a comparison of models that confirms on sealed rows. The same fit and
  scoring run inside the development rows (the last ones kept out of the fit); the standard error
  of the paired bootstrap, scaled to the number of sealed rows, is all that is kept.

- ``simulated``: a difference of two means on a continuous outcome with independent rows, from
  the outcome's own shape on the exploration rows (``simulated``).

``twin_folds`` (the outcome shuffled) marks a comparison read on the development rows: it gives no
power, since without a signal the folds differ far less than they will.

A plan's power uses the normal approximation where no degrees of freedom are known yet, two-sided,
at the alpha the multiplicity leaves for one comparison (Bonferroni bound, the worst case of
Holm)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from statistics import NormalDist, stdev
from typing import Any

from logos_design.model import Diagnosis, PowerPoint

_STANDARD_NORMAL = NormalDist()
NOT_APPLICABLE = "This question estimates no difference with a rule, so there is no power to check."


def _alpha(alpha: float, comparisons: int, multiplicity: str) -> float:
    if comparisons > 1 and multiplicity not in ("none", "none_needed"):
        return alpha / comparisons
    return alpha


@lru_cache(maxsize=64)
def critical(alpha: float, df: float | None = None):
    """How many true standard errors an estimate must lie from zero to be significant, two-sided,
    over the spreads studies of ``df`` degrees of freedom measure, each as likely; one value, the
    normal's, with no ``df``."""
    import numpy as np
    from scipy import stats

    if df is None:
        return np.array([stats.norm.ppf(1 - alpha / 2)])
    at = (np.arange(20_000) + 0.5) / 20_000
    return stats.t.ppf(1 - alpha / 2, df) * np.sqrt(stats.chi2.ppf(at, df) / df)


def power(margin: float, se: float, alpha: float, df: float | None = None) -> float:
    """Two-sided power to find a true difference of ``margin`` with this standard error, under a
    t test on ``df`` degrees of freedom or, without, a normal one: the one the plan promises and
    the one a result is read with."""
    if se <= 0:
        return 1.0 if margin != 0 else alpha
    shift = abs(margin) / se
    if df is None:
        z = _STANDARD_NORMAL.inv_cdf(1 - alpha / 2)
        return _STANDARD_NORMAL.cdf(shift - z) + _STANDARD_NORMAL.cdf(-shift - z)
    from scipy import stats

    c = critical(alpha, df)
    return float((stats.norm.sf(c - shift) + stats.norm.cdf(-c - shift)).mean())


def meaningful(margin: float, se: float, alpha: float, sesoi: float) -> float:
    """The chance the interval lies wholly beyond ``sesoi`` (the rule's 'meaningful')."""
    z = _STANDARD_NORMAL.inv_cdf(1 - alpha / 2)
    if se <= 0:
        return 1.0 if margin > sesoi else 0.0
    return 1 - _STANDARD_NORMAL.cdf((sesoi + z * se - margin) / se)


def equivalent(margin: float, se: float, alpha: float, sesoi: float) -> float:
    """The chance the interval lies wholly within ±``sesoi`` (the rule's 'equivalent')."""
    z = _STANDARD_NORMAL.inv_cdf(1 - alpha / 2)
    if se <= 0:
        return 1.0 if abs(margin) < sesoi else 0.0
    if sesoi <= z * se:
        return 0.0
    return _STANDARD_NORMAL.cdf((sesoi - z * se - margin) / se) - _STANDARD_NORMAL.cdf(
        (-sesoi + z * se - margin) / se
    )


def detectable(se: float, alpha: float, target: float, df: float | None = None) -> float:
    """The smallest true difference found with power ``target``, under the test of ``power``."""
    if df is not None:
        from scipy import optimize

        return se * float(optimize.brentq(lambda x: power(x, 1, alpha, df) - target, 1e-6, 1e4))
    return (_STANDARD_NORMAL.inv_cdf(1 - alpha / 2) + _STANDARD_NORMAL.inv_cdf(target)) * se


def _built(
    method: str,
    se: float,
    alpha: float,
    target: float,
    sesoi: float | None,
    margins: Sequence[float],
    inputs: dict[str, Any],
    note: str,
) -> Diagnosis:
    smallest = detectable(se, alpha, target)
    anchor = sesoi if sesoi is not None else smallest
    curve = [
        PowerPoint(
            margin=round(anchor * m, 6),
            power=round(power(anchor * m, se, alpha), 4),
            meaningful=None
            if sesoi is None
            else round(meaningful(anchor * m, se, alpha, sesoi), 4),
            equivalent=None
            if sesoi is None
            else round(equivalent(anchor * m, se, alpha, sesoi), 4),
        )
        for m in (0.0, *margins)
    ]
    at = None if sesoi is None else round(power(sesoi, se, alpha), 4)
    return Diagnosis(
        method=method,  # type: ignore[arg-type]
        alpha=round(alpha, 6),
        se=round(se, 6),
        detectable=round(smallest, 6),
        power_at_sesoi=at,
        equivalence_at_zero=None if sesoi is None else round(equivalent(0.0, se, alpha, sesoi), 4),
        curve=curve,
        inputs=inputs,
        note=note,
    )


def analytic(
    half_width: float,
    *,
    z: float,
    sesoi: float | None,
    alpha: float,
    target: float,
    margins: Sequence[float],
    comparisons: int,
    multiplicity: str,
    inputs: dict[str, Any],
) -> Diagnosis:
    a = _alpha(alpha, comparisons, multiplicity)
    se = half_width / z
    note = (
        "From the group sizes (counted on the rows the analysis reads) and the spread of the "
        "outcome alone, for a normal-approximation interval like the estimator's; the relation is "
        "not read. "
        + (
            "Without a smallest difference that matters the curve is drawn around the smallest "
            "detectable effect."
            if sesoi is None
            else ""
        )
    ).strip()
    return _built("analytic", se, a, target, sesoi, margins, inputs, note)


#: the one-sided level of the spread a study is planned with (Browne 1995: the 80% upper limit)
PLANNING_Z = 0.8416212335729143


def planning_spread(quantiles: Sequence[float], rows: int | None) -> tuple[float, float]:
    """The spread read on the exploration rows, and the one the power is planned with: its 80%
    upper confidence limit over the ``rows`` it was read on (Browne 1995), the variance's error
    taken from the outcome's own fourth moment so a heavy tail widens it. A skewed outcome's
    spread read on a few hundred rows is low more often than high (it misses the rare large
    values): read as it is, it promised 0.803 where the test found 0.751 (lognormal, log spread 1,
    60 rows against 60, from 480 exploration rows; the bench's calibration)."""
    import numpy as np

    values = np.asarray(quantiles, dtype=float)
    if len(values) < 2:
        return 0.0, 0.0
    variance = float(values.var(ddof=1))
    if not rows or rows < 4:
        return variance**0.5, variance**0.5
    m4 = float(np.mean((values - values.mean()) ** 4))
    error = max(m4 - variance**2 * (rows - 3) / (rows - 1), 0.0) / rows
    return variance**0.5, (variance + PLANNING_Z * error**0.5) ** 0.5


#: a group larger than this has its mean and spread drawn by the central limit theorem
ROWS_DRAWN_UP_TO = 2000


def _moments(values, n: int, k: int, rng):
    """``k`` draws of (mean, variance with ddof 1) of ``n`` rows of ``values``: the rows
    themselves for a small group, else the joint normal limit of the two (their covariance is the
    third central moment over n, so a skew still moves them together)."""
    import numpy as np

    if n <= ROWS_DRAWN_UP_TO:
        rows = values[rng.integers(0, len(values), (k, n))]
        return rows.mean(axis=1), rows.var(axis=1, ddof=1)
    mu = float(values.mean())
    centred = values - mu
    m2, m3, m4 = (float(np.mean(centred**p)) for p in (2, 3, 4))
    cov = np.array([[m2 / n, m3 / n], [m3 / n, max(m4 - m2**2, 0.0) / n]])
    drawn = rng.multivariate_normal([mu, m2 * n / (n - 1)], cov, size=k, method="svd")
    return drawn[:, 0], np.maximum(drawn[:, 1], 0.0)


@lru_cache(maxsize=128)
def _studies(quantiles: tuple[float, ...], n_a: int, n_b: int, seed: int, draws: int,
             base: float):  # fmt: skip
    """The estimate, standard error and degrees of freedom of each simulated study, by the
    interval the harness keeps: the wider of Welch's and Student's at the standard's ``base``
    level (harness.py). Cached: a plan is filled again many times with the same counts."""
    import numpy as np
    from scipy import stats

    values = np.asarray(quantiles, dtype=float)
    rng = np.random.default_rng(seed)
    out = []
    level = 1 - base / 2
    for start in range(0, draws, 100):  # in chunks: a large group stays within memory
        k = min(100, draws - start)
        (ma, va), (mb, vb) = _moments(values, n_a, k, rng), _moments(values, n_b, k, rng)
        welch = np.sqrt(va / n_a + vb / n_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = (va / n_a) ** 2 / (n_a - 1) + (vb / n_b) ** 2 / (n_b - 1)
            df = np.where(share > 0, (va / n_a + vb / n_b) ** 2 / share, n_a + n_b - 2)
        pooled = ((n_a - 1) * va + (n_b - 1) * vb) / (n_a + n_b - 2)
        student = np.sqrt(pooled * (1 / n_a + 1 / n_b))
        wider = stats.t.ppf(level, n_a + n_b - 2) * student > stats.t.ppf(level, df) * welch
        out.append((ma - mb, np.where(wider, student, welch), np.where(wider, n_a + n_b - 2, df)))
    e, se, df = (np.concatenate(x) for x in zip(*out, strict=True))
    return e, se, df


def simulated(
    quantiles: Sequence[float],
    n_a: int,
    n_b: int,
    *,
    sesoi: float | None,
    alpha: float,
    target: float,
    margins: Sequence[float],
    comparisons: int,
    multiplicity: str,
    inputs: dict[str, Any],
    seed: int,
    base: float = 0.05,
    draws: int = 2000,
    rows: int | None = None,
) -> Diagnosis:
    """A difference of two means, from the outcome's own shape on the exploration rows (pooled
    over both groups, so no relation is read): ``draws`` studies drawn from ``quantiles`` with
    the planned group sizes, each read as the harness and Execution read it (the wider of Welch's
    and Student's at the standard's level, tested at the level the family leaves), a true
    difference added to the first group. On a skewed outcome a small group misses its few large
    values, and the normal approximation then promised 0.083 where the test found 0.018 (the
    bench's calibration, 20 rows against 180). The quantiles are first scaled to the spread the
    study is planned with (``planning_spread``, over the ``rows`` they were read on). Seeded: the
    same plan, the same curve. A study with no spread at all detects nothing; when many do, power
    is not estimated (a limit of the data, said in the note), never a block."""
    import hashlib
    import json

    import numpy as np
    from scipy import stats

    a = _alpha(alpha, comparisons, multiplicity)
    values = tuple(float(v) for v in quantiles)
    read_sd, planned_sd = planning_spread(values, rows)
    if planned_sd > read_sd > 0:
        mean = sum(values) / len(values)
        values = tuple(mean + (v - mean) * planned_sd / read_sd for v in values)
    summary = {
        **inputs, "draws": draws, "seed": seed, "outcome_quantiles": len(values),
        "shape_rows": rows, "read_sd": round(read_sd, 6), "planned_sd": round(planned_sd, 6),
        "outcome_quantiles_sha256": hashlib.sha256(json.dumps(values).encode()).hexdigest(),
        "outcome_summary": {f"q{int(p * 100)}": round(float(np.quantile(values, p)), 6)
                            for p in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)},
    }  # fmt: skip
    e, se, df = _studies(values, n_a, n_b, seed, draws, base)
    real = np.isfinite(se) & (se > 0)
    flat = 1 - float(real.mean())
    if len(set(values)) < 3 or flat > 0.05:
        return Diagnosis(
            method="simulated", alpha=round(a, 6), inputs=summary,
            note=f"Power is not estimated: the outcome takes {len(set(values))} values on the "
            f"exploration rows and {flat:.0%} of the simulated studies have no spread at all, so "
            "an interval says nothing there. Read an inconclusive result as 'not detected with "
            "these data', never as 'no difference'.",
        )  # fmt: skip
    half = np.where(real, stats.t.ppf(1 - a / 2, np.where(real, df, 1)) * se, np.inf)

    def at(margin: float) -> tuple[float, float | None, float | None]:
        low, high = e + margin - half, e + margin + half
        beyond = float(np.mean((low > 0) | (high < 0)))
        if sesoi is None:
            return beyond, None, None
        return beyond, float(np.mean(low > sesoi)), float(np.mean((low > -sesoi) & (high < sesoi)))

    # the smallest true difference found with power ``target``: power grows with the difference
    finite = half[real]
    low_m, high_m = 0.0, float(np.max(finite) + np.max(np.abs(e))) + 1e-9
    for _ in range(60):
        middle = (low_m + high_m) / 2
        low_m, high_m = (middle, high_m) if at(middle)[0] < target else (low_m, middle)
    smallest = high_m if at(high_m)[0] >= target else None
    anchor = sesoi if sesoi is not None else (smallest or 0.0)
    curve = []
    for m in (0.0, *margins):
        power_m, meaningful_m, equivalent_m = at(anchor * m)
        curve.append(
            PowerPoint(
                margin=round(anchor * m, 6),
                power=round(power_m, 4),
                meaningful=None if meaningful_m is None else round(meaningful_m, 4),
                equivalent=None if equivalent_m is None else round(equivalent_m, 4),
            )
        )
    at_sesoi = None if sesoi is None else round(at(sesoi)[0], 4)
    note = (
        f"Simulated: {draws} studies drawn from the outcome on the exploration rows (pooled over "
        f"both groups, {len(values)} quantiles), {n_a} and {n_b} rows, each read by the interval "
        f"the analysis uses (the wider of Welch's and Student's), seed {seed}; groups above "
        f"{ROWS_DRAWN_UP_TO} rows have their mean and spread drawn by the central limit theorem. "
        "The relation is not read. A skewed outcome in a small group finds less than the normal "
        "approximation says."
    )
    return Diagnosis(
        method="simulated",
        alpha=round(a, 6),
        se=round(float(np.std(e, ddof=1)), 6),
        detectable=None if smallest is None else round(smallest, 6),
        power_at_sesoi=at_sesoi,
        equivalence_at_zero=None if sesoi is None else round(at(0.0)[2] or 0.0, 4),
        curve=curve,
        inputs=summary,
        note=note,
    )


def fold_differences(
    folds: Mapping[str, Sequence[Mapping[str, Any]] | None],
    baseline: str,
    compared: Sequence[str],
    metric: str,
) -> dict[str, list[float]]:
    """The difference compared − baseline of ``metric``, fold by fold, for each compared
    configuration that has it on at least two folds."""
    base = {
        (f["repeat"], f["fold"]): f.get(metric)
        for f in (folds.get(baseline) or [])
        if f.get(metric) is not None
    }
    found: dict[str, list[float]] = {}
    for config in compared:
        diffs = [
            float(f[metric]) - float(base[(f["repeat"], f["fold"])])
            for f in (folds.get(config) or [])
            if f.get(metric) is not None and (f["repeat"], f["fold"]) in base
        ]
        if len(diffs) >= 2:
            found[config] = diffs
    return found


def from_rehearsal(
    rehearsal: Mapping[str, Any],
    *,
    sesoi: float | None,
    alpha: float,
    target: float,
    margins: Sequence[float],
    comparisons: int,
    multiplicity: str,
    inflation: float = 1.0,
) -> Diagnosis | None:
    """The diagnosis of a comparison of models that confirms on sealed rows, from the rehearsal of
    that scoring inside the development rows: the noisiest comparison decides. ``inflation``: how
    much larger the noise of the sealed rows may be, so power is a band."""
    spreads = {k: float(v) for k, v in (rehearsal.get("se") or {}).items() if v}
    if not spreads:
        return None
    worst = max(spreads, key=lambda c: spreads[c])
    se, wide = spreads[worst], spreads[worst] * inflation
    a = _alpha(alpha, comparisons, multiplicity)
    note = (
        f"From a rehearsal of the confirmation on {rehearsal['rows']} development rows kept out "
        f"of the fit, scaled to the {rehearsal['sealed_rows']} sealed rows; only the noise of the "
        "comparison is kept, never its size, and no sealed row is read. "
    )
    if rehearsal.get("ordered"):
        note += (
            "The sealed rows come later in time, so their noise may differ more: the band is "
            "wide, and a change of period can still go beyond it."
        )
    inputs = {
        "se": {c: round(x, 6) for c, x in spreads.items()},
        "noisiest": worst,
        "rows": rehearsal["rows"],
        "sealed_rows": rehearsal["sealed_rows"],
    }
    found = _built("sealed_rehearsal", se, a, target, sesoi, margins, inputs, note.strip())
    if inflation <= 1:
        return found
    low_at = None if sesoi is None else round(power(sesoi, wide, a), 4)
    return found.model_copy(
        update={
            "band": [
                PowerPoint(
                    margin=c.margin,
                    power=round(power(c.margin, wide, a), 4),
                    meaningful=None
                    if sesoi is None
                    else round(meaningful(c.margin, wide, a, sesoi), 4),
                    equivalent=None
                    if sesoi is None
                    else round(equivalent(c.margin, wide, a, sesoi), 4),
                )
                for c in found.curve
            ],
            "power_at_sesoi_low": low_at,
            "detectable_high": round(detectable(wide, a, target), 6),
            "inflation": inflation,
        }
    )


def from_twin(differences: Mapping[str, Sequence[float]], *, alpha: float) -> Diagnosis | None:
    """A comparison of models read on the development rows: the twin's folds (the outcome
    shuffled) show it runs, not what it can detect. Their noise was 3 to 30 times smaller than
    the noise of the result they stood for, so no power is given."""
    if not differences:
        return None
    return Diagnosis(
        method="twin_folds",
        alpha=alpha,
        inputs={
            "twin_spread": {c: round(stdev(d), 6) for c, d in differences.items()},
            "folds_read": min(len(d) for d in differences.values()),
        },
        note="Power is not estimated: this plan reads its result on the development rows, and "
        "their noise cannot be known before that result. Read an inconclusive result as 'not "
        "detected with these data', never as 'no difference'.",
    )


def pending(alpha: float) -> Diagnosis:
    """Not run yet, at the level it will be read at."""
    return Diagnosis(
        method="pending",
        alpha=alpha,
        note="Run the dry run: a design that confirms on sealed rows rehearses that scoring on "
        "development rows and reads the noise of the comparison.",
    )


def not_applicable() -> Diagnosis:
    return Diagnosis(method="not_applicable", note=NOT_APPLICABLE)
