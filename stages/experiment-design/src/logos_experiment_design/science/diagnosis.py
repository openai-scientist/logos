"""Design diagnosis of one analysis program by simulation on a twin.

The twin is built only from released aggregates and holds no relation between the outcome and
anything else. The diagnosis plants an effect on the prepared frame of the program, finds the
planted strength whose population effect equals the smallest effect of interest (SESOI), and then
runs the program on many fresh twins to measure power, bias and interval coverage. It also runs
the program on permuted exposures to measure the false-positive rate, and fixes the program's
output on one seeded twin as a golden digest. Every number comes from code."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import pandas as pd
from logos_analysis.frame import build_analysis
from logos_analysis.registry import Analysis, NotComputedError, estimate
from logos_analysis.registry import diagnose as run_diagnostics
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.jobs import Estimate
from scipy import stats

from logos_experiment_design.science.models import CalculationRequest, Quantity
from logos_experiment_design.science.registry import calculate

#: The largest planted strength tried; the latent correlation it gives is above 0.99.
GAMMA_MAX = 10.0
#: The share of the SESOI within which a population effect counts as equal to it.
THETA_TOLERANCE = 0.01
_SIGNIFICANT_DIGITS = 10
#: The direction of a hypothesis that predicts no effect that matters: the diagnosis measures how
#: often the interval falls inside the SESOI band.
EQUIVALENCE = "≈ 0"
_POWER_CALCULATOR = "power_two_groups"
_NO_INTERVAL = "no interval: coverage and bias not diagnosed"
_TWO_GROUP_FAMILIES = (AnalysisFamily.mean_difference, AnalysisFamily.linear_regression)
# the streams of seeds a diagnosis derives from its golden seed
_BIG, _REPLICATE, _NULL_TWIN, _PLANT, _PERMUTE = 1, 2, 3, 4, 5


class DiagnosisError(Exception):
    """The program does not run on the twin, so no diagnosis can be made; the message says why."""


@dataclass(frozen=True)
class DiagnosisSettings:
    alpha: float = 0.05
    power_reps: int = 200
    min_permutations: int = 200
    big_factor: int = 10
    max_rows: int = 200_000
    seconds: float = 600.0
    golden_seed: int = 20251027
    bisection_max: int = 20


def _seed(settings: DiagnosisSettings, stream: int, index: int = 0) -> int:
    sequence = np.random.SeedSequence([settings.golden_seed, stream, index])
    return int(sequence.generate_state(1)[0])


# -- running the program ------------------------------------------------------------------------


def program_sha256(program: IndexedExperiment) -> str:
    """The digest of the program (canonical JSON) and of the installed analysis library, so a
    change of either changes the digest."""
    body = {"program": program.model_dump(mode="json"), "logos_analysis": version("logos-analysis")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _try_estimate(analysis: Analysis, name: AnalysisFamily | None) -> Estimate | NotComputedError:
    try:
        return estimate(analysis, name)
    except NotComputedError as error:
        return error
    except Exception:  # a library failure on this data is a row that cannot be computed
        return NotComputedError("error")


def _try_diagnostics(analysis: Analysis, name: AnalysisFamily | None):
    try:
        return run_diagnostics(analysis, name)
    except Exception:  # a diagnostic that cannot run is not a finding
        return []


def _estimate(analysis: Analysis) -> Estimate | str:
    """The estimate of the program's family; when a declared fallback's condition holds (the
    estimate failed for that reason, or the diagnostic is bad) the estimate of the fallback's
    family. The reason text when nothing computes."""
    row = analysis.row
    result = _try_estimate(analysis, row.family)
    diagnostics = _try_diagnostics(analysis, row.family) if row.fallbacks else []
    for fallback in row.fallbacks:
        failed = isinstance(result, NotComputedError) and result.reason == fallback.when
        bad = any(d.check == fallback.when and d.bad for d in diagnostics)
        if failed or bad:
            result = _try_estimate(analysis, fallback.use)
            break
    return result.reason if isinstance(result, NotComputedError) else result


def _prepare(
    program: IndexedExperiment, card: DataCard, frame: pd.DataFrame, seed: int
) -> Analysis | str:
    try:
        return build_analysis(frame, card, program, np.ones(len(frame), dtype=bool), seed)
    except NotComputedError as error:
        return error.reason
    except Exception:  # a library failure on this data is a program that cannot be computed
        return "error"


def compile_program(
    program: IndexedExperiment, card: DataCard, frame: pd.DataFrame, seed: int
) -> Estimate | str:
    """The estimate of the program on ``frame`` (all rows), or the reason it cannot be computed."""
    analysis = _prepare(program, card, frame, seed)
    return analysis if isinstance(analysis, str) else _estimate(analysis)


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


# -- golden output ------------------------------------------------------------------------------


def _significant(value: object) -> object:
    if isinstance(value, float):
        return float(f"{value:.{_SIGNIFICANT_DIGITS}g}")
    return value


def golden(program: IndexedExperiment, card: DataCard, frame: pd.DataFrame, seed: int) -> dict:
    """The program's estimate on ``frame`` with every number rounded to 10 significant digits,
    and the sha256 of its canonical JSON. A program that does not compute gives its reason."""
    result = compile_program(program, card, frame, seed)
    if isinstance(result, str):
        body: dict = {"not_computed": result}
    else:
        body = {k: _significant(v) for k, v in result.model_dump(mode="json").items()}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), "estimate": body}


# -- closed form --------------------------------------------------------------------------------


def _closed_form(analysis: Analysis, sesoi: float, alpha: float) -> dict | None:
    """The power of the pooled two-sample t test at the SESOI, for a two-group comparison of a
    numeric outcome (family mean difference or linear regression), with the outcome's standard
    deviation and the group sizes of the twin, from the ``power_two_groups`` calculator."""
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
    request = CalculationRequest(
        calculator_id=_POWER_CALCULATOR,
        effect=Quantity(value=sesoi, provenance="assumption"),
        sd=Quantity(value=spread, provenance="assumption"),
        n_groups=[int(n) for n in sizes],
        alpha=alpha,
        sidedness="two_sided",
    )
    result = calculate(request, frozenset({_POWER_CALCULATOR}))
    if result.status != "computed" or result.power is None:
        return None
    return {"calculator": _POWER_CALCULATOR, "power": result.power}


# -- the diagnosis ------------------------------------------------------------------------------


#: The shares of the time cap the planted-strength search and the replicates may use; the
#: permutations and the golden output get the rest.
_SEARCH_SHARE = 0.3
_REPLICATE_SHARE = 0.8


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
        result = _estimate(plant(big, sign * gamma, plant_seed))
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


def diagnose(
    program: IndexedExperiment,
    card: DataCard,
    draw: Callable[[int, int], pd.DataFrame],
    n: int,
    sesoi: float,
    direction: str,
    settings: DiagnosisSettings,
) -> dict:
    """The design diagnosis of ``program`` on twins of ``n`` rows (``draw(n, seed)`` gives one).

    ``sesoi`` is the smallest effect of interest on the program's metric; ``direction`` is
    ``"> 0"``, ``"< 0"``, ``"!= 0"`` or ``"≈ 0"``. ``"!= 0"`` is diagnosed with a positive effect.
    ``"≈ 0"`` predicts an effect inside the SESOI band: its power is the share of null replicates
    (no effect) whose interval lies inside the band, and its false-positive rate is the share of
    replicates with the effect planted at the SESOI whose interval lies inside the band; the
    permutations do not run. The result has the keys of the per-hypothesis entry of the plan,
    except ``twin`` and ``split``. Counts are the work done: a diagnosis that reaches the time cap
    stops and reports them with ``stopped_by_time_cap``. ``power.reps`` counts the replicate twins
    run; ``planted.reps`` counts those that computed an estimate (a replicate that does not compute
    is not a detection). A program whose estimate has no interval is not diagnosed for coverage and
    bias; ``notes`` says so. Raises ``DiagnosisError`` when the program does not compute on the big
    twin."""
    started = time.monotonic()
    sign = -1 if direction == "< 0" else 1
    equivalence = direction == EQUIVALENCE
    capped = False
    notes: list[str] = []

    # One fit on a twin of ``n`` rows times the program; every later phase budgets with it. The
    # twin is also the one the permutations use.
    null_seed = _seed(settings, _NULL_TWIN)
    twin = _prepare(program, card, draw(n, null_seed), null_seed)
    fit_seconds = 0.0
    if not isinstance(twin, str):
        _estimate(twin)
        fit_seconds = time.monotonic() - started
    # the golden output and the closed form still run after the last phase
    deadline = started + settings.seconds - 2 * fit_seconds
    search_deadline = started + _SEARCH_SHARE * settings.seconds
    replicate_deadline = started + _REPLICATE_SHARE * settings.seconds - 2 * fit_seconds
    unit = fit_seconds * (2 if equivalence else 1)

    big_n = big_size(n, settings, fit_seconds)
    big = _prepare(program, card, draw(big_n, _seed(settings, _BIG)), _seed(settings, _BIG))
    if isinstance(big, str):
        raise DiagnosisError(f"the program does not compute on the twin: {big}")
    baseline = _estimate(big)
    if isinstance(baseline, str):
        raise DiagnosisError(f"the program does not compute on the twin: {baseline}")
    interval = baseline.ci_low != baseline.ci_high
    if not interval:
        notes.append(_NO_INTERVAL)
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
    detected = replicates = 0
    for i in range(settings.power_reps):
        if time.monotonic() + unit > replicate_deadline:
            capped = True
            break
        replicates += 1
        seed = _seed(settings, _REPLICATE, i)
        analysis = _prepare(program, card, draw(n, seed), seed)
        if isinstance(analysis, str):
            continue
        if equivalence:  # the twin holds no effect: its interval is that of a null replicate
            null = _estimate(analysis)
            detected += int(not isinstance(null, str) and _inside(null, sesoi))
        result = _estimate(plant(analysis, gamma, _seed(settings, _PLANT, i + 1)))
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

    permutations = significant = 0
    if equivalence:
        notes.append(
            "equivalence: power is the share of null replicates whose interval lies inside the "
            "SESOI band; the false-positive rate is the share of replicates with the effect at "
            "the SESOI whose interval lies inside the band"
        )
        significant = sum(_inside(e, sesoi) for e in estimates)
        false_positive_rate = significant / reps if reps else 0.0
    else:
        if not isinstance(twin, str):
            rng = np.random.default_rng(_seed(settings, _PERMUTE))
            for _ in range(settings.min_permutations):
                if time.monotonic() + fit_seconds > deadline:
                    capped = True
                    break
                order = rng.permutation(len(twin.frame))
                permuted = twin.frame.copy()
                for column in twin.row.exposure:
                    permuted[column] = twin.frame[column].to_numpy()[order]
                result = _estimate(dataclasses.replace(twin, frame=permuted))
                if isinstance(result, str):
                    continue
                permutations += 1
                significant += int(result.p_value < settings.alpha)
        false_positive_rate = significant / permutations if permutations else 0.0

    golden_seed = settings.golden_seed
    golden_frame = draw(n, golden_seed)
    reference = _prepare(program, card, golden_frame, golden_seed)
    closed = (
        None
        if equivalence or isinstance(reference, str)
        else _closed_form(reference, sesoi, settings.alpha)
    )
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
        "null": {"permutations": permutations, "false_positive_rate": false_positive_rate},
        "closed_form": closed,
        "notes": notes,
        "fit_seconds": fit_seconds,
        "big_n": big_n,
        "golden": golden(program, card, golden_frame, golden_seed),
        "seconds": time.monotonic() - started,
        "stopped_by_time_cap": capped,
    }
