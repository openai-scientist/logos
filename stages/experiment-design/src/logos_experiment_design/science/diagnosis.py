"""Design diagnosis of one analysis program by simulation on a twin.

The twin is built only from released aggregates and holds no relation between the outcome and
anything else. The diagnosis plants an effect on the prepared frame of the program, finds the
planted strength whose population effect equals the smallest effect of interest (SESOI), and then
runs the program on many fresh twins, as drawn and with the effect planted: the first measure the
false-positive rate, the second power, bias and interval coverage. It fixes the program's output
on one seeded twin as a golden digest. Every number comes from code."""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import estimate_program, golden, prepare, program_sha256
from logos_analysis.registry import Analysis
from logos_analysis.registry.contract import differs_in_outcome_units, having
from logos_analysis.verdict import verdict_at_alpha
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.jobs import Estimate
from scipy import stats

from logos_experiment_design.science.models import CalculationRequest, Quantity
from logos_experiment_design.science.registry import calculate

#: The largest planted strength tried; the latent correlation it gives is above 0.99.
GAMMA_MAX = 10.0
#: The share of the SESOI within which a population effect counts as equal to it.
THETA_TOLERANCE = 0.01
#: The direction of a hypothesis that predicts no effect that matters: the diagnosis measures how
#: often the interval falls inside the SESOI band.
EQUIVALENCE = "≈ 0"
_POWER_CALCULATOR = "power_two_groups"
#: The most rows the search for the rows a SESOI needs will try.
_MAX_TOTAL = 10_000_000
#: The multiples of the SESOI at which the sensitivity of the power is shown.
SENSITIVITY_FACTORS = (0.5, 1.0, 2.0)
_NO_INTERVAL = "no interval: coverage and bias not diagnosed"
_NO_SENSITIVITY = (
    "no closed form for this program: the power at half and double the SESOI is not shown"
)
#: The families whose closed-form power is that of two groups: the contract families whose
#: estimate is a difference in outcome units, plus mean_difference.
_TWO_GROUP_FAMILIES = having(differs_in_outcome_units) | {AnalysisFamily.mean_difference}
# the streams of seeds a diagnosis derives from its golden seed
_BIG, _REPLICATE, _NULL_TWIN, _PLANT = 1, 2, 3, 4
#: What the false-positive rate of a diagnosis was measured on: the replicates with no effect
#: (``p`` below the level), or, for an equivalence, the replicates with the effect at the SESOI
#: (interval inside the band).
NULL_REPLICATES, AT_SESOI = "null_replicates", "replicates_at_sesoi"
#: The parts of a diagnosis, in the order they run, as ``progress`` names them.
TWIN, STRENGTH, REPLICATES, GOLDEN = ("twin", "planted_strength", "replicates", "golden_output")
#: The loop of replicates reports its place this many times.
_PROGRESS_STEPS = 4

#: ``progress(part, done, total)``: a part of the diagnosis starts (``done`` 0) or has run
#: ``done`` of its ``total`` rounds. It carries counts of work only, never a value of a result.
Progress = Callable[[str, int, int], None]


def _quiet(part: str, done: int, total: int) -> None:
    """The progress of a diagnosis no one follows."""


def _step(total: int) -> int:
    return max(1, -(-total // _PROGRESS_STEPS))


class DiagnosisError(Exception):
    """The program does not run on the twin, so no diagnosis can be made; the message says why."""


@dataclass(frozen=True)
class RepeatedUnits:
    """How the rows of the analysis repeat a unit: the number of units and the share of the
    variance of the exposure and of the outcome that lies between units (each in 0 to 1)."""

    n_units: int
    icc_exposure: float
    icc_outcome: float


def design_effect(rows: int, units: RepeatedUnits) -> float:
    """The factor by which repeated units inflate the variance of a regression coefficient:
    ``1 + (m - 1) * icc_exposure * icc_outcome`` for ``m`` rows per unit (Kish 1965; Moulton
    1986). An exposure fixed within a unit has ``icc_exposure`` 1, which gives the design effect
    ``1 + (m - 1) * icc`` of a trial that randomises whole units. Never below 1."""
    per_unit = rows / units.n_units
    return max(1.0, 1.0 + (per_unit - 1.0) * units.icc_exposure * units.icc_outcome)


@dataclass(frozen=True)
class DiagnosisSettings:
    alpha: float = 0.05
    power_reps: int = 200
    big_factor: int = 10
    max_rows: int = 200_000
    seconds: float = 600.0
    golden_seed: int = 20251027
    bisection_max: int = 20


def _seed(settings: DiagnosisSettings, stream: int, index: int = 0) -> int:
    sequence = np.random.SeedSequence([settings.golden_seed, stream, index])
    return int(sequence.generate_state(1)[0])


# -- planting -----------------------------------------------------------------------------------


def _order_key(analysis: Analysis, name: str) -> np.ndarray:
    """A column as numbers that sort it: the value, or the position in the level order."""
    column = analysis.frame[name]
    if pd.api.types.is_numeric_dtype(column):
        return column.to_numpy(dtype=float)
    order = list(analysis.levels.get(name, []))
    order += sorted(set(column.unique()) - set(order))
    event = analysis.row.event_level
    if name == analysis.row.outcome[0] and event in order:
        order.remove(event)  # the event ranks highest, so a positive strength raises its rate
        order.append(event)
    position = {level: i for i, level in enumerate(order)}
    return np.array([position[v] for v in column], dtype=float)


def _exposure_score(analysis: Analysis) -> np.ndarray:
    """The standardized exposure: the indicator of the non-reference level for two levels, the
    value for a number, the position in the level order for more levels."""
    name = analysis.row.exposure[0]
    column = analysis.frame[name]
    if pd.api.types.is_numeric_dtype(column):
        score = column.to_numpy(dtype=float)
    else:
        seen = set(column.unique())
        levels = [level for level in analysis.levels.get(name, []) if level in seen]
        levels += sorted(seen - set(levels))
        if len(levels) == 2:
            reference = analysis.row.reference_level
            reference = reference if reference in levels else levels[0]
            score = (column.to_numpy() != reference).astype(float)
        else:
            score = _order_key(analysis, name)
    spread = score.std()
    return (score - score.mean()) / spread if spread > 0 else np.zeros(len(score))


def plant(analysis: Analysis, gamma: float, seed: int) -> Analysis:
    """The analysis with an effect of strength ``gamma`` of the exposure on the outcome.

    The outcome becomes latent normal scores of its ranks (ties broken at random from ``seed``);
    with ``s`` the standardized exposure, the latent score ``z`` becomes
    ``(z + gamma * s) / sqrt(1 + gamma**2)``, and the new outcome is the original outcome's
    empirical quantile at the rank of that score. Taking the rank, not the normal CDF, keeps the
    outcome's marginal exactly: a binary exposure makes the shifted score a mixture of two
    normals, and the normal CDF would move mass between levels. The outcome keeps its values, its
    support and its marginal: categories stay categories and integers stay integers."""
    if gamma == 0:
        return analysis
    name = analysis.row.outcome[0]
    values = analysis.frame[name].to_numpy()
    n = len(values)
    key = _order_key(analysis, name)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), key))  # sorted by value, ties in a random order
    ranks = np.empty(n)
    ranks[order] = np.arange(n)
    latent = stats.norm.ppf((ranks + 0.5) / n)
    shifted = (latent + gamma * _exposure_score(analysis)) / math.sqrt(1 + gamma**2)
    picked = np.empty(n, dtype=int)  # the rank of each shifted score
    picked[np.argsort(shifted, kind="stable")] = np.arange(n)
    frame = analysis.frame.copy()
    frame[name] = pd.Series(values[order][picked], index=frame.index, dtype=frame[name].dtype)
    return dataclasses.replace(analysis, frame=frame)


# -- closed form --------------------------------------------------------------------------------


def _two_group_inputs(analysis: Analysis) -> tuple[float, list[int]] | None:
    """The outcome's standard deviation and the group sizes of the twin, for a two-group
    comparison of a numeric outcome (family mean difference or linear regression)."""
    row = analysis.row
    if row.family not in _TWO_GROUP_FAMILIES or len(row.exposure) != 1 or len(row.outcome) != 1:
        return None
    exposure = analysis.frame[row.exposure[0]]
    outcome = analysis.frame[row.outcome[0]]
    sizes = exposure.value_counts()
    if len(sizes) != 2:
        return None
    if pd.api.types.is_numeric_dtype(outcome):
        numbers = outcome.to_numpy(dtype=float)
    else:
        try:
            numbers = np.array([float(v) for v in outcome])
        except ValueError:
            return None
    spread = float(numbers.std(ddof=1))
    if not spread > 0:
        return None
    return spread, [int(n) for n in sizes]


def _power_at(effect: float, spread: float, sizes: list[int], alpha: float) -> float | None:
    """The power the ``power_two_groups`` calculator gives for ``effect``, or None."""
    request = CalculationRequest(
        calculator_id=_POWER_CALCULATOR,
        effect=Quantity(value=effect, provenance="assumption"),
        sd=Quantity(value=spread, provenance="assumption"),
        n_groups=sizes,
        alpha=alpha,
        sidedness="two_sided",
    )
    result = calculate(request, frozenset({_POWER_CALCULATOR}))
    return result.power if result.status == "computed" else None


def _split(total: int, sizes: list[int]) -> list[int]:
    """``total`` rows split in the ratio of ``sizes``, each group with at least 2 rows."""
    first = min(max(2, round(total * sizes[0] / sum(sizes))), total - 2)
    return [first, total - first]


def _required_total_at_ratio(
    effect: float, spread: float, sizes: list[int], alpha: float, target_power: float
) -> int | None:
    """The smallest total of rows, split in the ratio of ``sizes``, at which the power of the
    ``power_two_groups`` calculator reaches ``target_power``; None when it does not compute."""

    def reaches(total: int) -> bool | None:
        power = _power_at(effect, spread, _split(total, sizes), alpha)
        return None if power is None else power >= target_power

    low, high = 4, 8  # high is doubled until it reaches the target
    while True:
        done = reaches(high)
        if done is None:
            return None
        if done:
            break
        low, high = high, high * 2
        if high > _MAX_TOTAL:
            return None
    while high - low > 1:  # the smallest total in (low, high]; low does not reach
        middle = (low + high) // 2
        done = reaches(middle)
        if done is None:
            return None
        low, high = (low, middle) if done else (middle, high)
    return high


def required_n_at_sesoi(entry: dict, target_power: float) -> int | None:
    """The rows of both groups together needed to reach ``target_power`` at the SESOI of a
    diagnosis entry, with the groups in the ratio the twin has. Equal groups use the
    ``independent_pooled_t`` calculator; unequal groups use the smallest total at which the
    ``power_two_groups`` calculator reaches the target. None when the entry holds no outcome
    spread (no closed form) or the calculator does not compute."""
    sensitivity = entry.get("sesoi_sensitivity") or {}
    spread = sensitivity.get("sd")
    if not spread:
        return None
    sizes = sensitivity.get("sizes")
    if sizes and len(sizes) == 2 and sizes[0] != sizes[1]:
        return _required_total_at_ratio(
            abs(entry["sesoi"]), spread, sizes, entry["alpha"], target_power
        )
    request = CalculationRequest(
        calculator_id="independent_pooled_t",
        model="Pooled two-sample t test",
        contrast_type="superiority",
        direction="increase",
        outcome_kind="continuous",
        alpha=entry["alpha"],
        sidedness="two_sided",
        effect=Quantity(value=abs(entry["sesoi"]), provenance="assumption"),
        sd=Quantity(value=spread, provenance="assumption"),
        target_power=target_power,
        common_variance=True,
        unit_of_randomization="unit",
        unit_of_analysis="unit",
    )
    result = calculate(request, frozenset({"independent_pooled_t"}))
    if result.status != "computed" or result.required_n_per_arm is None:
        return None
    return 2 * result.required_n_per_arm


def _closed_form(analysis: Analysis, sesoi: float, alpha: float) -> dict | None:
    """The power of the pooled two-sample t test at the SESOI, for a two-group comparison of a
    numeric outcome, with the outcome's standard deviation and the group sizes of the twin."""
    inputs = _two_group_inputs(analysis)
    if inputs is None:
        return None
    power = _power_at(sesoi, inputs[0], inputs[1], alpha)
    return None if power is None else {"calculator": _POWER_CALCULATOR, "power": power}


def _sensitivity(analysis: Analysis, sesoi: float, alpha: float) -> dict | None:
    """How the power moves with the SESOI at half, as planned and double: each SESOI, the SESOI
    in units of the outcome's standard deviation, and the power of the ``power_two_groups``
    calculator. It holds the twin's group sizes and spread only, never an estimate of the data."""
    inputs = _two_group_inputs(analysis)
    if inputs is None:
        return None
    spread, sizes = inputs
    points = []
    for factor in SENSITIVITY_FACTORS:
        power = _power_at(sesoi * factor, spread, sizes, alpha)
        if power is None:
            return None
        points.append(
            {
                "factor": factor,
                "sesoi": sesoi * factor,
                "standardized_sesoi": sesoi * factor / spread,
                "power": power,
            }
        )
    return {"calculator": _POWER_CALCULATOR, "sd": spread, "sizes": sizes, "points": points}


# -- the diagnosis ------------------------------------------------------------------------------


#: The share of the time cap the planted-strength search may use; the replicates and the golden
#: output get the rest.
_SEARCH_SHARE = 0.3


def big_size(n: int, settings: DiagnosisSettings, fit_seconds: float = 0.0) -> int:
    """Rows of the big twin that finds the planted strength and measures the twin's fidelity.

    The search may need ``bisection_max + 1`` fits on the big twin, and a fit takes about as long
    as it did on ``n`` rows times the ratio of the rows. A slow program (many covariate levels,
    an ordinal model) would spend the whole time cap on the search, so the big twin has only as
    many multiples of ``n`` as the search share of the cap affords, never fewer than one."""
    multiple = float(settings.big_factor)
    if fit_seconds > 0:
        affordable = _SEARCH_SHARE * settings.seconds / ((settings.bisection_max + 1) * fit_seconds)
        multiple = min(multiple, max(1.0, affordable))
    return min(int(n * multiple), settings.max_rows)


def _find_gamma(
    big: Analysis,
    baseline: Estimate,
    sesoi: float,
    sign: int,
    plant_seed: int,
    settings: DiagnosisSettings,
    deadline: float,
    fit_seconds: float = 0.0,
) -> tuple[float, float, str, bool]:
    """The strength whose population effect equals the SESOI (signed): bisection on the big twin.

    The effect of a strength is the program's estimate on the planted twin minus the baseline, its
    estimate on the same twin with nothing planted. The baseline holds the sampling noise of the
    twin, which the planted twin shares, so the difference is stable where the estimate alone
    would move by its standard error. A strength at which the program does not compute, or at
    which a fallback of another metric ran (a fit that separates), counts as too strong. Returns
    the signed strength, its population effect, the metric and whether time ran out."""
    evaluations = 0
    failure = ""

    def theta(gamma: float) -> tuple[float, str] | None:
        nonlocal evaluations, failure
        evaluations += 1
        result = estimate_program(plant(big, sign * gamma, plant_seed))
        if isinstance(result, str):
            failure = result
            return None
        if result.metric != baseline.metric:
            failure = f"a fallback of metric {result.metric} ran instead of {baseline.metric}"
            return None
        return sign * (result.value - baseline.value), result.metric

    best: tuple[float, float, str] | None = None

    def keep(gamma: float, found: tuple[float, str]) -> None:
        nonlocal best
        if best is None or abs(found[0] - sesoi) < abs(best[1] - sesoi):
            best = (gamma, found[0], found[1])

    top = theta(GAMMA_MAX)
    if top is not None:
        keep(GAMMA_MAX, top)
    low, high = 0.0, GAMMA_MAX
    stopped = False
    # otherwise the SESOI is beyond the strongest planted effect
    if top is None or top[0] >= sesoi:
        while evaluations < settings.bisection_max:
            if time.monotonic() + fit_seconds > deadline:
                stopped = True
                break
            middle = (low + high) / 2
            found = theta(middle)
            if found is None:
                high = middle
                continue
            keep(middle, found)
            if abs(found[0] - sesoi) <= THETA_TOLERANCE * sesoi:
                break
            low, high = (middle, high) if found[0] < sesoi else (low, middle)
    if best is None:
        raise DiagnosisError(
            f"the program does not compute on the twin with a planted effect: {failure}"
        )
    return sign * best[0], sign * best[1], best[2], stopped


def _inside(estimate: Estimate, sesoi: float) -> bool:
    """Whether the 95 % interval lies inside the band from minus to plus the SESOI."""
    return -sesoi < estimate.ci_low and estimate.ci_high < sesoi


def _shares(
    estimates: Sequence[Estimate], table: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]
) -> dict[str, Any]:
    """The share of ``estimates`` the verdict rule reads as each verdict the table can give. Empty
    ``shares`` when there is no estimate: nothing was computed."""
    named = [
        row["verdict"]
        for row in table
        if not set(row.get("condition") or {}) & {"never", "estimate_available"}
    ]
    counts = dict.fromkeys(named, 0)
    for estimate in estimates:
        counts[verdict_at_alpha(estimate.model_dump(), table, rule)] += 1
    total = len(estimates)
    return {
        "replicates": total,
        "shares": {v: c / total for v, c in counts.items()} if total else {},
    }


def _outcomes(
    table: Sequence[Mapping[str, Any]],
    sesoi: float,
    direction: str,
    alpha: float,
    at_sesoi: Sequence[Estimate],
    at_null: Sequence[Estimate],
) -> dict[str, Any]:
    """How likely each verdict is under the plan, from the replicates of the diagnosis."""
    rule = {"sesoi": sesoi, "direction": direction, "alpha": alpha}
    return {
        "alpha": alpha,
        "note": (
            f"Each replicate is read by the verdict rule of the judge at level {alpha:.4g}, "
            "with no adjustment for the other hypotheses of the plan."
        ),
        "at_sesoi": _shares(at_sesoi, table, rule),
        "at_null": _shares(at_null, table, rule),
    }


def diagnose(
    program: IndexedExperiment,
    card: DataCard,
    draw: Callable[[int, int], pd.DataFrame],
    n: int,
    sesoi: float,
    direction: str,
    settings: DiagnosisSettings,
    units: RepeatedUnits | None = None,
    table: Sequence[Mapping[str, Any]] | None = None,
    progress: Progress = _quiet,
) -> dict:
    """The design diagnosis of ``program`` on twins of ``n`` rows (``draw(n, seed)`` gives one).

    ``sesoi`` is the smallest effect of interest on the program's metric; ``direction`` is
    ``"> 0"``, ``"< 0"``, ``"!= 0"`` or ``"≈ 0"``. ``"!= 0"`` is diagnosed with a positive effect.
    Each replicate is a fresh twin. The program runs on it as drawn (a null replicate: the twin's
    outcome is independent of everything, so this is a draw from no effect) and with the effect
    planted at the SESOI. The false-positive rate is the share of null replicates whose p is below
    ``alpha``; ``null`` says what it was measured on, over how many tables, and its Monte Carlo
    error. ``"≈ 0"`` predicts an effect inside the SESOI band: its power is the share of null
    replicates whose interval lies inside the band, and its false-positive rate is the share of
    replicates with the effect planted at the SESOI whose interval lies inside the band. The
    result has the keys of the per-hypothesis entry of the plan,
    except ``twin`` and ``split``. Counts are the work done: a diagnosis that reaches the time cap
    stops and reports them with ``stopped_by_time_cap``. ``power.reps`` counts the replicate twins
    run; ``planted.reps`` counts those that computed an estimate (a replicate that does not compute
    is not a detection). A program whose estimate has no interval is not diagnosed for coverage and
    bias; ``notes`` says so. Raises ``DiagnosisError`` when the program does not compute on the big
    twin.

    ``units`` says that the ``n`` rows repeat a unit. A twin has independent rows, so the diagnosis
    then runs on twins of ``n / design_effect`` rows, the rows that carry as much information as
    the clustered ones; the result's ``repeated_units`` entry states both counts.

    ``table`` is the interpretation table of the hypothesis. With it the result holds ``outcomes``:
    the share of the replicates at the SESOI and of the replicates at no effect that the verdict
    rule of the judge reads as each verdict, at the level of the diagnosis with no adjustment for
    a family.

    ``progress`` hears when each part starts and where the loops are: counts of rounds run,
    never an estimate, a share or whether a round computed."""
    started = time.monotonic()
    progress(TWIN, 0, 1)
    sign = -1 if direction == "< 0" else 1
    equivalence = direction == EQUIVALENCE
    capped = False
    notes: list[str] = []
    repeated = None
    if units is not None:
        effect = design_effect(n, units)
        repeated = {
            "n_rows": n,
            "n_units": units.n_units,
            "icc_exposure": units.icc_exposure,
            "icc_outcome": units.icc_outcome,
            "design_effect": effect,
            "n_effective": max(1, round(n / effect)),
        }
        n = repeated["n_effective"]
        notes.append(
            f"repeated units: {repeated['n_rows']} rows in {units.n_units} units carry the "
            f"information of {n} independent rows (design effect {effect:.2f})"
        )

    # One fit on a twin of ``n`` rows times the program; every later phase budgets with it.
    null_seed = _seed(settings, _NULL_TWIN)
    twin = prepare(program, card, draw(n, null_seed), null_seed)
    fit_seconds = 0.0
    if not isinstance(twin, str):
        estimate_program(twin)
        fit_seconds = time.monotonic() - started
    # the golden output and the closed form still run after the last phase
    deadline = started + settings.seconds - 2 * fit_seconds
    search_deadline = started + _SEARCH_SHARE * settings.seconds
    unit = 2 * fit_seconds  # a replicate runs the program with no effect and with the effect

    big_n = big_size(n, settings, fit_seconds)
    big = prepare(program, card, draw(big_n, _seed(settings, _BIG)), _seed(settings, _BIG))
    if isinstance(big, str):
        raise DiagnosisError(f"the program does not compute on the twin: {big}")
    baseline = estimate_program(big)
    if isinstance(baseline, str):
        raise DiagnosisError(f"the program does not compute on the twin: {baseline}")
    interval = baseline.ci_low != baseline.ci_high
    if not interval:
        notes.append(_NO_INTERVAL)
    progress(STRENGTH, 0, settings.bisection_max + 1)
    gamma, theta, metric, stopped = _find_gamma(
        big,
        baseline,
        sesoi,
        sign,
        _seed(settings, _PLANT),
        settings,
        search_deadline,
        fit_seconds * big_n / n,
    )
    capped |= stopped
    del big

    estimates: list[Estimate] = []
    nulls: list[Estimate] = []
    detected = replicates = 0
    for i in range(settings.power_reps):
        if i % _step(settings.power_reps) == 0:
            progress(REPLICATES, i, settings.power_reps)
        if time.monotonic() + unit > deadline:
            capped = True
            break
        replicates += 1
        seed = _seed(settings, _REPLICATE, i)
        analysis = prepare(program, card, draw(n, seed), seed)
        if isinstance(analysis, str):
            continue
        # the twin holds no effect, so the program on it is a null replicate
        null = estimate_program(analysis)
        if not isinstance(null, str):
            nulls.append(null)
            detected += int(equivalence and _inside(null, sesoi))
        result = estimate_program(plant(analysis, gamma, _seed(settings, _PLANT, i + 1)))
        if isinstance(result, str):
            continue
        estimates.append(result)
        if not equivalence:
            right_sign = direction == "!= 0" or (result.value > 0) == (sign > 0)
            detected += int(result.p_value < settings.alpha and right_sign)
    values = np.array([e.value for e in estimates])
    reps = len(estimates)
    covered = sum(e.ci_low <= theta <= e.ci_high for e in estimates)
    power = detected / replicates if replicates else 0.0

    if equivalence:
        notes.append(
            "equivalence: power is the share of null replicates whose interval lies inside the "
            "SESOI band; the false-positive rate is the share of replicates with the effect at "
            "the SESOI whose interval lies inside the band"
        )
        measured_on, counted = AT_SESOI, reps
        significant = sum(_inside(e, sesoi) for e in estimates)
    else:
        measured_on, counted = NULL_REPLICATES, len(nulls)
        significant = sum(e.p_value < settings.alpha for e in nulls)
    false_positive_rate = significant / counted if counted else 0.0

    progress(GOLDEN, 0, 1)
    golden_seed = settings.golden_seed
    golden_frame = draw(n, golden_seed)
    reference = prepare(program, card, golden_frame, golden_seed)
    closed = sensitivity = None
    if not equivalence and not isinstance(reference, str):
        closed = _closed_form(reference, sesoi, settings.alpha)
        sensitivity = _sensitivity(reference, sesoi, settings.alpha)
    if sensitivity is None:
        notes.append(_NO_SENSITIVITY)
    return {
        "program_sha256": program_sha256(program),
        "sesoi": sesoi,
        "direction": direction,
        "metric": metric,
        "alpha": settings.alpha,
        "planted": {
            "gamma": gamma,
            "theta": theta,
            "reps": reps,
            "interval": interval,
            "coverage": covered / reps if reps and interval else 0.0,
            "bias": float(values.mean() - theta) if reps and interval else 0.0,
            "mcse_bias": float(values.std(ddof=1) / math.sqrt(reps))
            if reps > 1 and interval
            else 0.0,
            "mean_estimate": float(values.mean()) if reps else 0.0,
        },
        "power": {
            "value": power,
            "reps": replicates,
            "mcse": math.sqrt(power * (1 - power) / replicates) if replicates else 0.0,
            "n": n,
        },
        "null": {
            "measured_on": measured_on,
            "replicates": counted,
            "false_positive_rate": false_positive_rate,
            "mcse": math.sqrt(false_positive_rate * (1 - false_positive_rate) / counted)
            if counted
            else 0.0,
            # the field an older plan read stays, with what it says now: no exposure is shuffled
            "permutations": 0,
        },
        **(
            {}
            if table is None
            else {"outcomes": _outcomes(table, sesoi, direction, settings.alpha, estimates, nulls)}
        ),
        "closed_form": closed,
        "sesoi_sensitivity": sensitivity,
        "notes": notes,
        **({} if repeated is None else {"repeated_units": repeated}),
        "fit_seconds": fit_seconds,
        "big_n": big_n,
        # a reader of the plan (the review, the PI) must not take this estimate for one on the data
        "golden": {
            **golden(program, card, golden_frame, golden_seed),
            "drawn_on": "a synthetic twin in which the outcome has no relation with any column: "
            "a reproducibility digest of the program, not a result on any rows of the data",
        },
        "seconds": time.monotonic() - started,
        "stopped_by_time_cap": capped,
    }
