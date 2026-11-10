"""The tables families against R (``tables_reference.R``).

Every value is compared to 1e-6. chi_square, the p value of fisher_exact and the p values of
two_proportion and mcnemar come from R functions (``chisq.test``, ``fisher.test``,
``prop.test``, ``binom.test``). Written out by hand in the R script: the Newcombe interval of
two_proportion, the Wald interval of mcnemar, the estimate and exact conditional interval of
fisher_exact (``fisher.test`` solves them with a coarse tolerance), and the noncentral
chi-square interval of chi_square (R's ``pchisq`` with ``ncp``, inverted by ``uniroot``).
"""

import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.artifacts import IndexedExperiment

from logos_analysis.registry import Analysis, NotComputedError, diagnose, estimate

FIXTURES = Path(__file__).parent.parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "tables_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "tables_reference.csv", dtype=str, keep_default_na=False)
TOLERANCE = 1e-6


def _analysis(frame: pd.DataFrame, family: str, **row) -> Analysis:
    fields = {
        "experiment_id": "A1", "type": "analysis", "hypothesis_ids": ["H1"], "datasets": ["D1"],
        "baselines": [], "metrics": [], "controls": [], "plan_section": "## A1", "family": family,
        **row,
    }  # fmt: skip
    return Analysis(row=IndexedExperiment(**fields), frame=frame, levels={}, seed=1)


def _scenario(name: str) -> Analysis:
    block = DATA[DATA.scenario == name]
    if name.startswith("chi"):
        return _analysis(
            pd.DataFrame({"group": block.x, "outcome": block.y}),
            "chi_square", exposure=["group"], outcome=["outcome"],
        )  # fmt: skip
    if name.startswith("mcnemar"):
        return _analysis(
            pd.DataFrame({"before": block.x, "after": block.y}),
            "mcnemar", outcome=["before", "after"], event_level="yes",
        )  # fmt: skip
    return _analysis(
        pd.DataFrame({"group": block.x, "outcome": block.y}),
        name if name == "two_proportion" else "fisher_exact",
        exposure=["group"], outcome=["outcome"], reference_level="ctl", event_level="yes",
    )  # fmt: skip


SCENARIOS = list(REFERENCE["expected"])


def test_the_reference_generator_is_the_one_that_wrote_the_fixture():
    digest = hashlib.sha256((FIXTURES / "tables_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == digest


@pytest.mark.parametrize("name", SCENARIOS)
def test_estimate_matches_r(name):
    expected = REFERENCE["expected"][name]
    result = estimate(_scenario(name))
    for field in ("ci_low", "ci_high", "ci90_low", "ci90_high", "p_value"):
        assert getattr(result, field) == pytest.approx(expected[field], abs=TOLERANCE), field
    assert result.value == pytest.approx(expected["estimate"], abs=TOLERANCE)
    assert result.n_used == expected["n_used"]
    assert result.min_cell == expected["min_cell"]


@pytest.mark.parametrize(
    "name", [n for n in SCENARIOS if "min_expected" in REFERENCE["expected"][n]]
)
def test_expected_count_diagnostic_matches_r(name):
    expected = REFERENCE["expected"][name]["min_expected"]
    (check,) = diagnose(_scenario(name))
    assert check.check == "expected_cell_below_5"
    assert check.value == pytest.approx(expected, abs=TOLERANCE)
    assert check.bad == (expected < 5)


def test_a_small_table_flags_the_diagnostic():
    (check,) = diagnose(_scenario("mcnemar_zero"))
    assert check.bad


def test_metrics_and_intervals_contain_the_estimate():
    metrics = {}
    for name in SCENARIOS:
        result = estimate(_scenario(name))
        metrics[name] = result.metric
        assert result.ci_low <= result.value <= result.ci_high
        assert result.ci_low <= result.ci90_low <= result.ci90_high <= result.ci_high
    assert metrics["chi_3x3"] == "cramers_v"
    assert metrics["fisher"] == "log_odds_ratio"
    assert metrics["two_proportion"] == "difference_of_proportions"
    assert metrics["mcnemar"] == "log_discordant_ratio"


def _frame(groups: list[tuple[str, str, int]]) -> pd.DataFrame:
    rows = [(g, o) for g, o, count in groups for _ in range(count)]
    return pd.DataFrame(rows, columns=["group", "outcome"])


@pytest.mark.parametrize("family", ["fisher_exact", "two_proportion"])
def test_more_events_in_the_other_group_gives_a_positive_estimate(family):
    frame = _frame([("ctl", "no", 30), ("ctl", "yes", 10), ("trt", "no", 15), ("trt", "yes", 25)])
    analysis = _analysis(
        frame, family, exposure=["group"], outcome=["outcome"],
        reference_level="ctl", event_level="yes",
    )  # fmt: skip
    assert estimate(analysis).value > 0
    flipped = _analysis(
        frame, family, exposure=["group"], outcome=["outcome"],
        reference_level="trt", event_level="yes",
    )  # fmt: skip
    assert estimate(flipped).value < 0
    assert estimate(flipped).value == pytest.approx(-estimate(analysis).value)


def test_mcnemar_estimate_is_positive_when_the_second_outcome_is_the_event_more_often():
    frame = pd.DataFrame(
        {
            "first": ["no"] * 12 + ["yes"] * 3 + ["no"] * 10,
            "second": ["yes"] * 12 + ["no"] * 3 + ["no"] * 10,
        }
    )
    analysis = _analysis(frame, "mcnemar", outcome=["first", "second"], event_level="yes")
    assert estimate(analysis).value == pytest.approx(math.log(12 / 3))


def test_mcnemar_adds_one_half_to_both_counts_when_one_is_zero():
    frame = pd.DataFrame({"first": ["no"] * 4 + ["yes"] * 2, "second": ["yes"] * 4 + ["yes"] * 2})
    analysis = _analysis(frame, "mcnemar", outcome=["first", "second"], event_level="yes")
    result = estimate(analysis)
    assert result.value == pytest.approx(math.log(4.5 / 0.5))
    assert result.p_value == pytest.approx(0.125)


def test_chi_square_ignores_the_reference_level_and_the_event_level():
    result = estimate(_scenario("chi_3x3"))
    assert 0 < result.value < 1


def _reason(analysis: Analysis) -> str:
    with pytest.raises(NotComputedError) as caught:
        estimate(analysis)
    return caught.value.reason


@pytest.mark.parametrize("family", ["fisher_exact", "two_proportion"])
def test_a_two_level_outcome_needs_reference_and_event_levels(family):
    frame = _frame([("ctl", "no", 5), ("ctl", "yes", 5), ("trt", "no", 5), ("trt", "yes", 5)])
    base = {"exposure": ["group"], "outcome": ["outcome"]}
    levels = {"reference_level": "ctl", "event_level": "yes"}
    assert _reason(_analysis(frame, family, **base, event_level="yes")) == "levels"
    assert _reason(_analysis(frame, family, **base, reference_level="ctl")) == "levels"
    assert (
        _reason(_analysis(frame, family, **base, reference_level="zzz", event_level="yes"))
        == "levels"
    )
    assert (
        _reason(_analysis(frame, family, **base, reference_level="ctl", event_level="zzz"))
        == "levels"
    )
    assert estimate(_analysis(frame, family, **base, **levels)).value == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("family", ["fisher_exact", "two_proportion"])
def test_three_exposure_levels_are_not_a_two_by_two(family):
    frame = _frame([(g, o, 4) for g in ("a", "b", "c") for o in ("no", "yes")])
    analysis = _analysis(
        frame, family, exposure=["group"], outcome=["outcome"],
        reference_level="a", event_level="yes",
    )  # fmt: skip
    assert _reason(analysis) == "levels"


def test_fisher_with_an_empty_cell_is_separation():
    frame = _frame([("ctl", "no", 10), ("ctl", "yes", 2), ("trt", "no", 6), ("trt", "yes", 0)])
    analysis = _analysis(
        frame, "fisher_exact", exposure=["group"], outcome=["outcome"],
        reference_level="ctl", event_level="yes",
    )  # fmt: skip
    assert _reason(analysis) == "separation"


def test_missing_variables_and_empty_frames_are_not_computed():
    frame = _frame([("a", "x", 3), ("b", "y", 3)])
    assert (
        _reason(_analysis(frame, "chi_square", exposure=["group"], outcome=["nope"]))
        == "missing_variable"
    )
    assert _reason(_analysis(frame, "chi_square", exposure=["group"])) == "missing_variable"
    assert (
        _reason(_analysis(frame, "mcnemar", outcome=["group"], event_level="x"))
        == "missing_variable"
    )
    empty = frame.iloc[0:0]
    assert (
        _reason(_analysis(empty, "chi_square", exposure=["group"], outcome=["outcome"]))
        == "too_few_rows"
    )


def test_chi_square_needs_two_levels_on_both_sides():
    frame = _frame([("a", "x", 3), ("b", "x", 3)])
    assert (
        _reason(_analysis(frame, "chi_square", exposure=["group"], outcome=["outcome"])) == "levels"
    )


def test_a_numeric_column_is_not_a_categorical_variable():
    frame = pd.DataFrame({"group": [0.0, 1.0, 1.0, 0.0], "outcome": ["x", "y", "x", "y"]})
    assert (
        _reason(_analysis(frame, "chi_square", exposure=["group"], outcome=["outcome"])) == "levels"
    )


def test_diagnostics_of_an_uncomputable_row_are_empty():
    frame = _frame([("a", "x", 3), ("b", "x", 3)])
    analysis = _analysis(frame, "chi_square", exposure=["group"], outcome=["outcome"])
    assert diagnose(analysis) == []
