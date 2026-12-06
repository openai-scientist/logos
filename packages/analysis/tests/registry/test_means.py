import json
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from scipy import stats

from logos_analysis.registry import Analysis, estimate

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "means_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "means_reference.csv")
LEVELS = {"g2": ["a", "b"], "g3": ["low", "mid", "high"]}
SEED = 7

# Tolerance per family against the R reference. Welch, A12 (the Hanley-McNeil interval and
# the Mann-Whitney p are the same formulas), eta squared (the same noncentral F inversion),
# Pearson and Spearman use the same method as R. The Kruskal interval is a bootstrap with
# its own random stream, so it is compared loosely; its value and p are exact.
EXACT = 1e-6
BOOTSTRAP = 0.02

CASES = {
    # case: (family, outcome, exposure, reference_level)
    "mean_difference": (AnalysisFamily.mean_difference, "y", "g2", "a"),
    "rank_difference": (AnalysisFamily.rank_difference, "r", "g2", "a"),
    "anova": (AnalysisFamily.anova, "y", "g3", None),
    "kruskal": (AnalysisFamily.kruskal, "r", "g3", None),
    "pearson": (AnalysisFamily.pearson, "w", "x", None),
    "spearman": (AnalysisFamily.spearman, "s", "x", None),
}


def analysis(
    family, outcome, exposure, reference=None, frame=None, alpha=0.05, levels=None, seed=SEED
):
    row = IndexedExperiment(
        experiment_id="A1", type="analysis", hypothesis_ids=["H1"], datasets=["D1"],
        baselines=[], metrics=[], controls=[], plan_section="## A1", family=family,
        outcome=[outcome], exposure=[exposure], reference_level=reference, alpha=alpha,
    )  # fmt: skip
    frame = DATA if frame is None else frame
    return Analysis(row=row, frame=frame, levels=levels or LEVELS, seed=seed)


def case(name, **kwargs):
    return analysis(*CASES[name], **kwargs)


@pytest.mark.parametrize("name", list(CASES))
def test_family_matches_the_reference(name):
    expected = REFERENCE["cases"][name]
    got = estimate(case(name))
    ci_tolerance = BOOTSTRAP if name == "kruskal" else EXACT
    assert got.value == pytest.approx(expected["value"], abs=EXACT)
    assert got.p_value == pytest.approx(expected["p_value"], abs=EXACT, rel=1e-6)
    assert got.n_used == expected["n_used"]
    for field in ("ci_low", "ci_high", "ci90_low", "ci90_high"):
        assert getattr(got, field) == pytest.approx(expected[field], abs=ci_tolerance)


def test_a_higher_other_level_gives_a_positive_difference():
    for name in ("mean_difference", "rank_difference"):
        assert estimate(case(name)).value > 0


def test_the_sign_follows_the_reference_level():
    for name in ("mean_difference", "rank_difference"):
        family, outcome, exposure, _ = CASES[name]
        flipped = estimate(analysis(family, outcome, exposure, "b"))
        assert flipped.value == pytest.approx(-estimate(case(name)).value, abs=1e-12)


def test_a_positive_association_gives_a_positive_correlation():
    assert estimate(case("pearson")).value > 0
    assert estimate(case("spearman")).value > 0
    reversed_w = DATA.assign(w=-DATA["w"])
    assert estimate(case("pearson", frame=reversed_w)).value < 0


def test_the_welch_estimate_carries_the_standard_error_and_degrees_of_freedom_of_its_interval():
    got = estimate(case("mean_difference"))
    assert got.se is not None and got.df is not None
    half = stats.t.ppf(0.975, got.df) * got.se
    assert got.ci_low == pytest.approx(got.value - half)
    assert got.ci_high == pytest.approx(got.value + half)


@pytest.mark.parametrize(
    ("s", "p_value"),
    [
        ([1.0, 2.0, 3.0, 5.0, 4.0], 10 / 120),  # rho 0.9: 5 of 120 orders at least as far, twice
        ([1.0, 2.0, 3.0, 4.0, 5.0], 2 / 120),  # rho 1: one order each way, not p = 0
    ],
)
def test_spearman_on_few_rows_gives_the_exact_p_of_r(s, p_value):
    # R: cor.test(x, s, method = "spearman") is exact for few rows without ties
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "s": s})
    assert estimate(case("spearman", frame=frame)).p_value == pytest.approx(p_value, abs=1e-12)


def test_a_rank_difference_with_every_pair_one_way_has_an_interval_with_width():
    frame = pd.DataFrame({"r": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "g2": ["a"] * 3 + ["b"] * 3})
    got = estimate(case("rank_difference", frame=frame))
    assert got.value == 0.5
    assert got.ci_low < 0.5 and got.ci_high == 0.5  # 3 rows a side say little, not "exactly 1"
