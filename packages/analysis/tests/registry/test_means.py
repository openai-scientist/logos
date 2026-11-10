import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from scipy import stats

from logos_analysis.registry import Analysis, NotComputedError, estimate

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


def test_reference_generator_identity():
    sha = hashlib.sha256((FIXTURES / "means_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == sha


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


def test_the_equivalence_interval_follows_alpha():
    wide = estimate(case("mean_difference", alpha=0.05))
    narrow = estimate(case("mean_difference", alpha=0.2))
    assert narrow.ci90_high - narrow.ci90_low < wide.ci90_high - wide.ci90_low
    assert narrow.ci_low == wide.ci_low


def test_kruskal_is_repeatable_for_a_seed():
    first, again, other = (estimate(case("kruskal", seed=s)) for s in (3, 3, 4))
    assert (first.ci_low, first.ci_high) == (again.ci_low, again.ci_high)
    assert (first.ci_low, first.ci_high) != (other.ci_low, other.ci_high)
    assert first.value == other.value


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


def test_an_ordinal_outcome_is_read_in_card_order():
    order = ["never", "some", "often"]
    frame = DATA.assign(s=DATA["s"].map(lambda v: order[int(min(2, max(0, v - 3)))]))
    got = estimate(case("spearman", frame=frame, levels={**LEVELS, "s": order}))
    assert got.value > 0


@pytest.mark.parametrize("name", ["mean_difference", "rank_difference"])
def test_a_two_group_row_without_a_usable_reference_is_not_computed(name):
    family, outcome, exposure, _ = CASES[name]
    for reference in (None, "zzz"):
        with pytest.raises(NotComputedError) as caught:
            estimate(analysis(family, outcome, exposure, reference))
        assert caught.value.reason == "levels"


def test_group_counts_decide_the_levels():
    with pytest.raises(NotComputedError) as caught:
        estimate(case("anova", frame=DATA[DATA["g3"] != "mid"]))
    assert caught.value.reason == "levels"
    with pytest.raises(NotComputedError) as caught:
        estimate(case("mean_difference", frame=DATA.assign(g2="a")))
    assert caught.value.reason == "levels"


def test_a_column_missing_from_the_frame_is_missing_variable():
    with pytest.raises(NotComputedError) as caught:
        estimate(case("pearson", frame=DATA.drop(columns=["x"])))
    assert caught.value.reason == "missing_variable"


def test_too_few_rows_are_not_computed():
    one_each = pd.concat([DATA[DATA["g2"] == "a"].head(1), DATA[DATA["g2"] == "b"].head(1)])
    with pytest.raises(NotComputedError) as caught:
        estimate(case("mean_difference", frame=one_each))
    assert caught.value.reason == "too_few_rows"
    with pytest.raises(NotComputedError) as caught:
        estimate(case("pearson", frame=DATA.head(3)))
    assert caught.value.reason == "too_few_rows"


def test_a_constant_variable_is_an_error_not_a_number():
    flat = DATA.assign(x=1.0)
    for name in ("pearson", "spearman"):
        with pytest.raises(NotComputedError) as caught:
            estimate(case(name, frame=flat))
        assert caught.value.reason == "error"
    with pytest.raises(NotComputedError) as caught:
        estimate(case("mean_difference", frame=DATA.assign(y=5.0)))
    assert caught.value.reason == "error"


def test_a_perfect_correlation_stays_finite():
    frame = pd.DataFrame({"x": np.arange(10.0), "w": np.arange(10.0) * 2})
    got = estimate(case("pearson", frame=frame))
    assert got.value == pytest.approx(1.0)
    assert got.ci_low == pytest.approx(1.0) and got.ci_high == pytest.approx(1.0)


def test_the_welch_estimate_carries_the_standard_error_and_degrees_of_freedom_of_its_interval():
    got = estimate(case("mean_difference"))
    assert got.se is not None and got.df is not None
    half = stats.t.ppf(0.975, got.df) * got.se
    assert got.ci_low == pytest.approx(got.value - half)
    assert got.ci_high == pytest.approx(got.value + half)
