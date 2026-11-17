"""Design diagnosis by simulation on a twin: planted effect, power, false positives, golden."""

import math
from functools import cache

import numpy as np
import pandas as pd
import pytest
from logos_analysis.program import golden, program_sha256
from logos_analysis.registry import Analysis
from logos_analysis.twin import draw_twin, twin_card
from logos_contract.artifacts import IndexedExperiment
from logos_contract.jobs import Estimate
from logos_tables.relations import relations
from scipy import stats

from logos_experiment_design.science import diagnosis
from logos_experiment_design.science.diagnosis import (
    DiagnosisError,
    DiagnosisSettings,
    RepeatedUnits,
    design_effect,
    diagnose,
    plant,
)

N = 2_000
SESOI = 1.5
SETTINGS = DiagnosisSettings(power_reps=200)


def program(**changes) -> IndexedExperiment:
    base = {
        "experiment_id": "H1-main",
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["primary"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "plan_section": "Hypothesis H1",
        "rows": "all",
        "family": "linear_regression",
        "outcome": ["hours"],
        "exposure": ["group"],
        "reference_level": "control",
        "covariates": [],
    }
    return IndexedExperiment(**{**base, **changes})


@cache
def release() -> dict:
    rng = np.random.default_rng(3)
    n = 20_000
    age = np.clip(np.round(rng.normal(38, 11, n)), 18, 70)
    treated = rng.random(n) < 1 / (1 + np.exp(-(age - 38) / 10))
    table = pd.DataFrame(
        {
            "age": age,
            "group": np.where(treated, "treated", "control"),
            "hours": rng.gamma(9, 4.5, n),
        }
    ).astype(str)
    return relations(
        table,
        {
            "columns": [
                {"name": "age", "kind": "numeric"},
                {"name": "group", "kind": "categorical", "levels": ["control", "treated"]},
                {"name": "hours", "kind": "numeric"},
            ],
            "related": ["age", "group"],
            "min_cell": 5,
            "max_levels": 3,
        },
    )


@cache
def card():
    return twin_card(release(), [{"column": "age", "measure": "scale"}], 5)


def draw(n: int, seed: int) -> pd.DataFrame:
    return draw_twin(release(), card(), n, seed)


@cache
def result() -> dict:
    return diagnose(program(), card(), draw, N, SESOI, "> 0", SETTINGS)


def reference_power() -> float:
    """Pooled two-sample t power at the SESOI from the release (its sd and its group shares)."""
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    n1, n2 = N * share, N * (1 - share)
    ncp = SESOI / (answer["columns"]["hours"]["sd"] * math.sqrt(1 / n1 + 1 / n2))
    df = N - 2
    critical = stats.t.ppf(0.975, df)
    return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))


def test_result_has_the_keys_of_the_plan_entry():
    assert set(result()) == {
        "program_sha256",
        "sesoi",
        "direction",
        "metric",
        "alpha",
        "planted",
        "power",
        "null",
        "closed_form",
        "sesoi_sensitivity",
        "notes",
        "fit_seconds",
        "big_n",
        "golden",
        "seconds",
        "stopped_by_time_cap",
    }
    assert set(result()["planted"]) == {
        "gamma",
        "theta",
        "reps",
        "coverage",
        "bias",
        "mcse_bias",
        "mean_estimate",
        "interval",
    }
    assert set(result()["power"]) == {"value", "reps", "mcse", "n"}
    assert set(result()["null"]) == {
        "measured_on",
        "replicates",
        "false_positive_rate",
        "mcse",
        "permutations",
    }
    assert result()["null"]["permutations"] == 0, "no exposure is shuffled any more"
    assert result()["metric"] == "linear_coefficient"
    assert result()["stopped_by_time_cap"] is False
    assert result()["program_sha256"] == program_sha256(program())


def test_population_effect_of_the_planted_strength_equals_the_sesoi():
    planted = result()["planted"]
    assert planted["gamma"] > 0
    assert planted["theta"] == pytest.approx(SESOI, rel=0.02)


def test_intervals_cover_the_planted_effect_at_their_level():
    planted = result()["planted"]
    assert planted["reps"] == SETTINGS.power_reps
    mcse = math.sqrt(0.95 * 0.05 / planted["reps"])
    assert abs(planted["coverage"] - 0.95) <= 3 * mcse


def test_estimates_are_unbiased_for_the_planted_effect():
    planted = result()["planted"]
    assert abs(planted["bias"]) <= 3 * planted["mcse_bias"]
    assert planted["mean_estimate"] == pytest.approx(planted["theta"] + planted["bias"])


def test_power_matches_the_noncentral_t_reference():
    power = result()["power"]
    assert power["reps"] == SETTINGS.power_reps
    assert power["n"] == N
    assert 0.3 < power["value"] < 0.95
    assert abs(power["value"] - reference_power()) <= 3 * power["mcse"]
    assert power["mcse"] == pytest.approx(
        math.sqrt(power["value"] * (1 - power["value"]) / power["reps"])
    )


def test_closed_form_is_the_power_of_the_registry_calculator_for_the_twin():
    closed = result()["closed_form"]
    assert closed["calculator"] == "power_two_groups"
    assert closed["power"] == pytest.approx(reference_power(), abs=0.02)


def test_sensitivity_gives_the_power_at_half_and_double_the_sesoi():
    sensitivity = result()["sesoi_sensitivity"]
    assert sensitivity["calculator"] == "power_two_groups"
    points = sensitivity["points"]
    assert [p["factor"] for p in points] == [0.5, 1.0, 2.0]
    assert [p["sesoi"] for p in points] == [0.5 * SESOI, SESOI, 2 * SESOI]
    powers = [p["power"] for p in points]
    assert powers == sorted(powers) and powers[0] < powers[1] < powers[2]
    assert points[1]["power"] == pytest.approx(result()["closed_form"]["power"])
    for point in points:
        assert point["standardized_sesoi"] == pytest.approx(point["sesoi"] / sensitivity["sd"])


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_sensitivity_power_matches_the_noncentral_t_reference(factor):
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    n1, n2 = N * share, N * (1 - share)
    sd = answer["columns"]["hours"]["sd"]
    ncp = factor * SESOI / (sd * math.sqrt(1 / n1 + 1 / n2))
    critical = stats.t.ppf(0.975, N - 2)
    expected = stats.nct.sf(critical, N - 2, ncp) + stats.nct.cdf(-critical, N - 2, ncp)
    (point,) = [p for p in result()["sesoi_sensitivity"]["points"] if p["factor"] == factor]
    assert point["power"] == pytest.approx(float(expected), abs=0.02)
    assert point["standardized_sesoi"] == pytest.approx(factor * SESOI / sd, rel=0.05)


def test_the_false_positive_rate_is_the_significant_share_of_the_null_replicates():
    entry = result()
    null = entry["null"]
    assert null["measured_on"] == diagnosis.NULL_REPLICATES
    # every replicate twin computed with no effect, the same twins the power was measured on
    assert null["replicates"] == entry["power"]["reps"] == SETTINGS.power_reps
    assert 0.02 <= null["false_positive_rate"] <= 0.08
    rate = null["false_positive_rate"]
    assert null["mcse"] == pytest.approx(math.sqrt(rate * (1 - rate) / null["replicates"]))


def test_the_null_replicates_see_an_effect_when_the_twin_holds_one():
    # positive control: the same count on twins whose outcome follows the exposure is not a
    # false-positive rate but a power, so the count can move away from the level
    def related(n: int, seed: int) -> pd.DataFrame:
        frame = draw(n, seed)
        shift = np.where(frame["group"] == "treated", 4 * SESOI, 0.0)
        frame["hours"] = pd.to_numeric(frame["hours"]) + shift
        return frame

    small = DiagnosisSettings(power_reps=30)
    entry = diagnose(program(), card(), related, N, SESOI, "> 0", small)
    assert entry["null"]["false_positive_rate"] > 0.5
    assert result()["null"]["false_positive_rate"] < 0.1


def test_diagnosis_is_repeatable():
    small = DiagnosisSettings(power_reps=20)
    first = diagnose(program(), card(), draw, N, SESOI, "> 0", small)
    second = diagnose(program(), card(), draw, N, SESOI, "> 0", small)
    for key in ("planted", "power", "null", "golden", "closed_form"):
        assert first[key] == second[key]


def test_golden_digest_is_identical_across_calls_and_changes_with_the_program():
    frame = draw(N, SETTINGS.golden_seed)
    first = golden(program(), card(), frame, SETTINGS.golden_seed)
    assert first == golden(program(), card(), frame, SETTINGS.golden_seed)
    assert first == result()["golden"]
    assert len(first["sha256"]) == 64
    assert first["estimate"]["metric"] == "linear_coefficient"
    other = golden(program(covariates=["age"]), card(), frame, SETTINGS.golden_seed)
    assert other["sha256"] != first["sha256"]


class Clock:
    """A clock that moves one second at each reading."""

    def __init__(self) -> None:
        self.now = -1.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_time_cap_stops_the_work_and_reports_the_counts(monkeypatch):
    monkeypatch.setattr(diagnosis.time, "monotonic", Clock())
    settings = DiagnosisSettings(power_reps=500, seconds=16.0)
    capped = diagnose(program(), card(), draw, 500, SESOI, "> 0", settings)
    assert capped["stopped_by_time_cap"] is True
    assert 0 < capped["power"]["reps"] < 500
    assert capped["planted"]["reps"] == capped["power"]["reps"]
    assert capped["null"]["replicates"] == capped["power"]["reps"]
    assert capped["golden"]["sha256"]  # the golden output is always made


def test_time_cap_before_any_work_still_reports_zero_counts():
    capped = diagnose(program(), card(), draw, 500, SESOI, "> 0", DiagnosisSettings(seconds=0.0))
    assert capped["stopped_by_time_cap"] is True
    assert capped["power"]["reps"] == 0
    assert capped["null"]["replicates"] == 0 and capped["null"]["mcse"] == 0.0
    assert capped["power"]["value"] == 0.0


def _heard(sesoi: float) -> tuple[dict, list[tuple[str, int, int]]]:
    heard: list[tuple[str, int, int]] = []
    settings = DiagnosisSettings(power_reps=8)
    entry = diagnose(
        program(), card(), draw, 500, sesoi, "> 0", settings, progress=lambda *a: heard.append(a)
    )
    return entry, heard


def test_progress_names_each_part_in_order_and_the_loops_at_a_coarse_step():
    entry, heard = _heard(SESOI)
    assert heard == [
        (diagnosis.TWIN, 0, 1),
        (diagnosis.STRENGTH, 0, SETTINGS.bisection_max + 1),
        *[(diagnosis.REPLICATES, i, 8) for i in (0, 2, 4, 6)],
        (diagnosis.GOLDEN, 0, 1),
    ]
    assert entry["power"]["reps"] == 8 and entry["null"]["replicates"] == 8


def _fits_by_part(monkeypatch, reps: int) -> dict[str, int]:
    """How many times each part of a diagnosis runs the program, read from the part progress
    last named when the fit starts."""
    counted: dict[str, int] = {}
    part = [""]
    real = diagnosis.estimate_program

    def counting(analysis):
        counted[part[0]] = counted.get(part[0], 0) + 1
        return real(analysis)

    monkeypatch.setattr(diagnosis, "estimate_program", counting)
    diagnose(
        program(),
        card(),
        draw,
        500,
        SESOI,
        "> 0",
        DiagnosisSettings(power_reps=reps),
        progress=lambda name, *_: part.__setitem__(0, name),
    )
    return counted


def test_a_replicate_runs_the_program_twice_and_no_part_shuffles_the_exposure(monkeypatch):
    eight = _fits_by_part(monkeypatch, 8)
    # one fit with no effect (the false-positive rate) and one with the effect (power) per table
    assert eight[diagnosis.REPLICATES] == 2 * 8
    assert set(eight) <= {diagnosis.TWIN, diagnosis.STRENGTH, diagnosis.REPLICATES}
    assert eight[diagnosis.STRENGTH] <= SETTINGS.bisection_max + 1
    # positive control: the counter sees the work grow with the replicates the settings ask for
    sixteen = _fits_by_part(monkeypatch, 16)
    assert sixteen[diagnosis.REPLICATES] == 2 * 16
    assert sixteen[diagnosis.STRENGTH] == eight[diagnosis.STRENGTH]


def test_progress_holds_counts_of_work_and_no_value_of_a_result():
    weak, heard_weak = _heard(0.2)
    strong, heard_strong = _heard(6.0)
    # positive control: the two diagnoses measure different things
    assert weak["planted"]["theta"] != strong["planted"]["theta"]
    assert weak["planted"]["mean_estimate"] != strong["planted"]["mean_estimate"]
    # what progress said depends on the settings only, never on what was measured
    assert heard_weak == heard_strong
    assert all(isinstance(done, int) and isinstance(total, int) for _, done, total in heard_weak)


def test_negative_direction_plants_a_negative_effect():
    small = DiagnosisSettings(power_reps=40)
    negative = diagnose(program(), card(), draw, N, SESOI, "< 0", small)
    assert negative["planted"]["gamma"] < 0
    assert negative["planted"]["theta"] == pytest.approx(-SESOI, rel=0.02)
    assert negative["power"]["value"] > 0.3  # the sign predicted is the sign planted


def test_two_sided_direction_plants_a_positive_effect():
    small = DiagnosisSettings(power_reps=10)
    two_sided = diagnose(program(), card(), draw, N, SESOI, "!= 0", small)
    assert two_sided["planted"]["theta"] == pytest.approx(SESOI, rel=0.02)


def test_unreachable_sesoi_reports_the_strongest_effect_it_could_plant():
    small = DiagnosisSettings(power_reps=5)
    huge = diagnose(program(), card(), draw, 500, 1e6, "> 0", small)
    assert huge["planted"]["theta"] < 1e6


def test_program_that_does_not_compute_is_an_error_naming_the_reason():
    with pytest.raises(DiagnosisError, match="levels"):
        diagnose(
            program(exposure=["group"], outcome=["group"]), card(), draw, 200, 1.0, "> 0", SETTINGS
        )


# -- planting -----------------------------------------------------------------------------------


def labelled(n: int = 6_000) -> Analysis:
    rng = np.random.default_rng(0)
    exposure = rng.choice(["a", "b"], n)
    outcome = rng.choice(["0", "1", "2", "3", "4"], n, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    frame = pd.DataFrame({"y": outcome, "x": exposure}, dtype=object)
    row = program(outcome=["y"], exposure=["x"], reference_level="a", covariates=[])
    return Analysis(
        row=row, frame=frame, levels={"y": ["0", "1", "2", "3", "4"], "x": ["a", "b"]}, seed=0
    )


def position(analysis: Analysis) -> pd.Series:
    return analysis.frame["y"].astype(int)


def test_plant_keeps_the_support_and_marginal_of_ordinal_labels():
    before = labelled()
    after = plant(before, 1.5, 3)
    assert set(after.frame["y"]) <= {"0", "1", "2", "3", "4"}
    assert after.frame["y"].dtype == object
    assert after.frame["x"].equals(before.frame["x"])
    shares = before.frame["y"].value_counts(normalize=True)
    planted = after.frame["y"].value_counts(normalize=True)
    for level in shares.index:
        assert planted[level] == pytest.approx(shares[level], abs=0.03)


def test_plant_moves_the_outcome_with_the_exposure_in_the_given_direction():
    before = labelled()
    up = plant(before, 1.0, 3)
    down = plant(before, -1.0, 3)
    for analysis, sign in ((up, 1), (down, -1)):
        high = position(analysis)[analysis.frame["x"] == "b"].mean()
        low = position(analysis)[analysis.frame["x"] == "a"].mean()
        assert sign * (high - low) > 0.5
    assert (
        abs(
            position(before)[before.frame["x"] == "b"].mean()
            - position(before)[before.frame["x"] == "a"].mean()
        )
        < 0.1
    )


def test_plant_keeps_integers_as_integers_and_is_deterministic():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {"y": rng.integers(0, 4, 3_000).astype(float), "x": rng.normal(size=3_000)}
    )
    analysis = Analysis(
        row=program(outcome=["y"], exposure=["x"], reference_level=None, covariates=[]),
        frame=frame,
        levels={},
        seed=0,
    )
    first = plant(analysis, 2.0, 9)
    assert set(first.frame["y"]) <= {0.0, 1.0, 2.0, 3.0}
    assert first.frame["y"].corr(first.frame["x"], method="spearman") > 0.5
    assert first.frame.equals(plant(analysis, 2.0, 9).frame)
    assert plant(analysis, 0.0, 9) is analysis
    assert analysis.frame["y"].tolist() == frame["y"].tolist()  # the input is not changed


def test_plant_with_a_given_strength_has_that_latent_correlation():
    rng = np.random.default_rng(2)
    n = 40_000
    frame = pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n)})
    analysis = Analysis(
        row=program(outcome=["y"], exposure=["x"], reference_level=None, covariates=[]),
        frame=frame,
        levels={},
        seed=0,
    )
    gamma = 1.0
    planted = plant(analysis, gamma, 4)
    expected = gamma / math.sqrt(1 + gamma**2)  # the Pearson correlation of the latent scores
    assert planted.frame["y"].corr(planted.frame["x"]) == pytest.approx(expected, abs=0.02)


# -- direction, level, interval ------------------------------------------------------------------


def categorical_release(levels: list[str], shares: list[float]):
    """A twin card and a draw for a two-group exposure and an independent categorical outcome."""
    rng = np.random.default_rng(4)
    n = 20_000
    table = pd.DataFrame(
        {"group": rng.choice(["control", "treated"], n), "y": rng.choice(levels, n, p=shares)}
    ).astype(str)
    answer = relations(
        table,
        {
            "columns": [
                {"name": "group", "kind": "categorical", "levels": ["control", "treated"]},
                {"name": "y", "kind": "categorical"},
            ],
            "related": ["group"],
            "min_cell": 5,
            "max_levels": 4,
        },
    )
    twin = twin_card(answer, [], 5)
    return twin, lambda size, seed: draw_twin(answer, twin, size, seed)


def categorical_program(**changes) -> IndexedExperiment:
    return program(outcome=["y"], exposure=["group"], reference_level="control", **changes)


@pytest.mark.parametrize("family", ["logistic_regression", "two_proportion"])
def test_a_positive_strength_raises_the_event_rate_when_the_event_is_the_majority_level(family):
    twin, draw_y = categorical_release(["yes", "no"], [0.7, 0.3])
    levels = [v.value for v in next(v for v in twin.variables if v.name == "y").values]
    assert levels[0] == "yes"  # released most frequent first: the event comes first
    sesoi = 0.05 if family == "two_proportion" else 0.3
    entry = diagnose(
        categorical_program(family=family, event_level="yes"),
        twin,
        draw_y,
        1_500,
        sesoi,
        "> 0",
        DiagnosisSettings(power_reps=5),
    )
    assert entry["planted"]["gamma"] > 0
    assert entry["planted"]["theta"] == pytest.approx(sesoi, rel=0.05)


def test_an_estimate_without_an_interval_is_diagnosed_on_power_and_false_positives_only():
    twin, draw_y = categorical_release(["a", "b", "c"], [0.5, 0.3, 0.2])
    entry = diagnose(
        categorical_program(family="multinomial_regression"),
        twin,
        draw_y,
        1_000,
        0.3,
        "> 0",
        DiagnosisSettings(power_reps=10),
    )
    assert entry["planted"]["interval"] is False
    assert "no interval: coverage and bias not diagnosed" in entry["notes"]
    assert entry["planted"]["coverage"] == 0.0 and entry["planted"]["bias"] == 0.0
    assert entry["null"]["replicates"] == 10 and entry["power"]["reps"] == 10
    assert entry["sesoi_sensitivity"] is None
    assert any("half and double" in note for note in entry["notes"])


def test_an_estimate_with_an_interval_carries_no_such_note():
    assert result()["planted"]["interval"] is True
    assert result()["notes"] == []
    assert result()["direction"] == "> 0"


def test_equivalence_power_counts_null_intervals_inside_the_band():
    entry = diagnose(program(), card(), draw, N, SESOI, "≈ 0", SETTINGS)
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    se = answer["columns"]["hours"]["sd"] * math.sqrt(1 / (N * share) + 1 / (N * (1 - share)))
    # a null estimate is normal around 0; its interval is inside the band when
    # |estimate| < SESOI - 1.96 se
    expected = 2 * stats.norm.cdf((SESOI - 1.959964 * se) / se) - 1
    assert abs(entry["power"]["value"] - expected) <= 3 * entry["power"]["mcse"] + 0.01
    # with the effect at the SESOI the upper end of the interval is above it 97.5 % of the time
    assert entry["null"]["false_positive_rate"] <= 0.08
    # measured on the replicates at the SESOI, not on the null ones
    assert entry["null"]["measured_on"] == diagnosis.AT_SESOI
    assert entry["null"]["replicates"] == entry["planted"]["reps"]
    assert entry["closed_form"] is None
    assert entry["planted"]["theta"] == pytest.approx(SESOI, rel=0.02)
    assert any("equivalence" in note for note in entry["notes"])


def test_the_diagnosis_records_the_level_it_tested_at():
    small = DiagnosisSettings(alpha=0.01, power_reps=40)
    entry = diagnose(program(), card(), draw, N, SESOI, "> 0", small)
    assert entry["alpha"] == 0.01
    assert entry["closed_form"]["power"] < result()["closed_form"]["power"]


class Plain:
    """A stand-in for a planted analysis that remembers the strength it was planted with."""

    def __init__(self, gamma: float) -> None:
        self.gamma = gamma


def fake_estimate(metric: str, value: float) -> Estimate:
    return Estimate(
        metric=metric,
        value=value,
        ci_low=value - 1,
        ci_high=value + 1,
        ci90_low=value - 1,
        ci90_high=value + 1,
        p_value=0.5,
        n_used=100,
    )


def test_a_strength_that_ends_in_a_fallback_metric_counts_as_not_computed(monkeypatch):
    # beyond a strength of 3 the fit separates and a fallback of another metric runs
    monkeypatch.setattr(diagnosis, "plant", lambda big, gamma, seed: Plain(gamma))
    monkeypatch.setattr(
        diagnosis,
        "estimate_program",
        lambda planted: (
            fake_estimate("log_odds", planted.gamma)
            if planted.gamma < 3
            else fake_estimate("fallback", 0.01)
        ),
    )
    gamma, theta, metric, stopped = diagnosis._find_gamma(
        None, fake_estimate("log_odds", 0.0), 1.0, 1, 0, DiagnosisSettings(), float("inf")
    )
    assert metric == "log_odds" and not stopped
    assert theta == pytest.approx(1.0, rel=0.02) and gamma == pytest.approx(1.0, rel=0.02)


def test_a_program_that_computes_at_no_strength_is_an_error(monkeypatch):
    monkeypatch.setattr(diagnosis, "plant", lambda big, gamma, seed: Plain(gamma))
    monkeypatch.setattr(diagnosis, "estimate_program", lambda planted: "separation")
    with pytest.raises(DiagnosisError, match="separation"):
        diagnosis._find_gamma(
            None, fake_estimate("log_odds", 0.0), 1.0, 1, 0, DiagnosisSettings(), float("inf")
        )


def test_a_slow_program_returns_within_the_cap_and_reports_the_counts(monkeypatch):
    import time

    real = diagnosis.estimate_program

    def slow(analysis):
        time.sleep(0.05)
        return real(analysis)

    monkeypatch.setattr(diagnosis, "estimate_program", slow)
    settings = DiagnosisSettings(power_reps=500, seconds=3.0)
    started = time.monotonic()
    entry = diagnose(program(), card(), draw, 500, SESOI, "> 0", settings)
    # the cap stops new work; a loaded machine stretches the last fits, so the overrun is counted
    # in measured fits, not in seconds
    overrun = time.monotonic() - started - settings.seconds
    assert overrun <= 3 * max(entry["fit_seconds"], 0.05) + 1.0
    assert entry["stopped_by_time_cap"] is True
    assert 0 < entry["power"]["reps"] < 500
    assert entry["fit_seconds"] >= 0.05


def test_the_big_twin_has_only_the_rows_the_search_share_of_the_cap_affords():
    settings = DiagnosisSettings(seconds=60.0, big_factor=10, max_rows=200_000)
    assert diagnosis.big_size(1000, settings) == 10_000  # no measured fit: the plain factor
    assert diagnosis.big_size(1000, settings, 0.01) == 10_000  # a fast program keeps it
    # 21 fits on the big twin may use 30 % of 60 s: 0.1 s a fit on 1000 rows gives 8.5 multiples
    assert diagnosis.big_size(1000, settings, 0.1) == 8_571
    assert diagnosis.big_size(1000, settings, 5.0) == 1_000  # never below the twin itself


# -- rows that repeat a unit ---------------------------------------------------------------------

UNITS = RepeatedUnits(n_units=300, icc_exposure=1.0, icc_outcome=0.6)
UNIT_ROWS = 2_400  # 300 units of 8 rows
UNIT_SESOI = 2.7
FEW = DiagnosisSettings(power_reps=200)


def reference_power_at(rows: float, sesoi: float) -> float:
    """Pooled two-sample t power for ``rows`` independent rows with the release's sd and shares."""
    answer = release()
    treated = next(
        lv["count"] for lv in answer["columns"]["group"]["levels"] if lv["label"] == "treated"
    )
    share = treated / answer["complete"]
    ncp = sesoi / (
        answer["columns"]["hours"]["sd"] * math.sqrt(1 / (rows * share) + 1 / (rows * (1 - share)))
    )
    df = rows - 2
    critical = stats.t.ppf(0.975, df)
    return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))


def test_the_design_effect_of_a_unit_level_exposure_is_one_plus_rows_less_one_times_icc():
    assert design_effect(UNIT_ROWS, UNITS) == pytest.approx(1 + 7 * 0.6)
    assert design_effect(UNIT_ROWS, RepeatedUnits(300, 0.5, 0.6)) == pytest.approx(1 + 7 * 0.3)
    assert design_effect(300, UNITS) == 1.0  # one row per unit repeats nothing
    assert design_effect(UNIT_ROWS, RepeatedUnits(300, 1.0, 0.0)) == 1.0


def test_an_outcome_icc_of_0_6_over_300_units_of_8_rows_gives_the_power_of_462_independent_rows():
    """The cluster-level calculation: 300 unit means of variance sd^2 (icc + (1 - icc) / 8) have
    the information of 300 / 0.65 = 461.5 independent rows. The same rows taken as independent
    give a power near 1."""
    clustered = diagnose(program(), card(), draw, UNIT_ROWS, UNIT_SESOI, "> 0", FEW, UNITS)
    independent = diagnose(program(), card(), draw, UNIT_ROWS, UNIT_SESOI, "> 0", FEW)
    expected = reference_power_at(300 / 0.65, UNIT_SESOI)
    assert expected == pytest.approx(0.574, abs=0.03)
    power = clustered["power"]
    assert abs(power["value"] - expected) <= 3 * power["mcse"] + 0.02
    assert clustered["closed_form"]["power"] == pytest.approx(expected, abs=0.03)
    assert independent["power"]["value"] > 0.95
    assert clustered["repeated_units"] == {
        "n_rows": UNIT_ROWS,
        "n_units": 300,
        "icc_exposure": 1.0,
        "icc_outcome": 0.6,
        "design_effect": pytest.approx(5.2),
        "n_effective": 462,
    }
    assert any("5.20" in note for note in clustered["notes"])
    assert "repeated_units" not in independent


def _table(direction: str = "> 0") -> list[dict]:
    from logos_experiment_design.report.interpretation import interpretation

    return interpretation("H1", {"direction": direction, "sesoi": SESOI}, "confirmatory")


def test_the_outcome_shares_sum_to_one_and_a_larger_n_makes_supported_more_likely():
    small = DiagnosisSettings(power_reps=60)
    few = diagnose(program(), card(), draw, 150, SESOI, "> 0", small, table=_table())
    many = diagnose(program(), card(), draw, N, SESOI, "> 0", small, table=_table())
    for entry in (few, many):
        for row in ("at_sesoi", "at_null"):
            found = entry["outcomes"][row]
            assert found["replicates"] > 0
            assert sum(found["shares"].values()) == pytest.approx(1.0)
        assert "contradicted" in entry["outcomes"]["at_sesoi"]["shares"]
    assert (
        many["outcomes"]["at_sesoi"]["shares"]["supported"]
        > few["outcomes"]["at_sesoi"]["shares"]["supported"]
    )
    assert many["outcomes"]["at_null"]["shares"]["supported"] < 0.2


def test_a_diagnosis_without_a_table_has_no_outcomes():
    entry = diagnose(
        program(),
        card(),
        draw,
        300,
        SESOI,
        "> 0",
        DiagnosisSettings(power_reps=5),
    )
    assert "outcomes" not in entry
    # the null replicates still run: they measure the false-positive rate
    assert entry["null"]["replicates"] == 5


def test_the_null_row_is_not_computed_when_no_replicate_time_is_left():
    capped = diagnose(
        program(),
        card(),
        draw,
        300,
        SESOI,
        "> 0",
        DiagnosisSettings(power_reps=5, seconds=0.0),
        table=_table(),
    )
    assert capped["outcomes"]["at_null"] == {"replicates": 0, "shares": {}}


def test_an_equivalence_plan_reads_at_least_its_power_as_supported():
    small = DiagnosisSettings(power_reps=40)
    entry = diagnose(program(), card(), draw, N, SESOI, "≈ 0", small, table=_table("≈ 0"))
    shares = entry["outcomes"]["at_null"]["shares"]
    # the verdict reads the interval of level 1 - 2 alpha, power the 95% interval
    assert shares["supported"] >= entry["power"]["value"]
