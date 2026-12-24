"""The tables families against R (``tables_reference.R``).

Every value is compared to 1e-6. chi_square, the p value of fisher_exact and the p values of
two_proportion and mcnemar come from R functions (``chisq.test``, ``fisher.test``,
``prop.test``, ``binom.test``). Written out by hand in the R script: the Newcombe interval of
two_proportion, the Wald interval of mcnemar, the estimate and exact conditional interval of
fisher_exact (``fisher.test`` solves them with a coarse tolerance), and the noncentral
chi-square interval of chi_square (R's ``pchisq`` with ``ncp``, inverted by ``uniroot``).
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.artifacts import IndexedExperiment

from logos_analysis.registry import Analysis, diagnose, estimate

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


#: which quantity each family of tables estimates
METRICS = {
    "chi_3x3": "cramers_v",
    "fisher": "log_odds_ratio",
    "two_proportion": "difference_of_proportions",
    "mcnemar": "log_discordant_ratio",
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_estimate_matches_r(name):
    expected = REFERENCE["expected"][name]
    result = estimate(_scenario(name))
    if name in METRICS:
        assert result.metric == METRICS[name]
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
