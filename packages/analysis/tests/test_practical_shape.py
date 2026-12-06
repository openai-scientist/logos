"""The practical scale and the shape of a numeric exposure, each against statsmodels built another
way: the practical change is the slope's HC3 contrast times the distance between two exposure
levels, and the adjusted mean of each fifth and the squared-term check are the formula interface's
counterfactual means and its squared term."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from logos_contract.artifacts import IndexedExperiment
from patsy import dmatrix
from scipy import stats

from logos_analysis.finding import group_estimates
from logos_analysis.practical import practical_scale
from logos_analysis.registry import Analysis, estimate
from logos_analysis.shape import exposure_shape

N = 600


def _analysis(curved: bool) -> Analysis:
    rng = np.random.default_rng(3)
    x = rng.gamma(4.0, 1.2, N)
    c = rng.normal(size=N)
    y = 2.0 - 0.7 * x + 0.5 * c + (0.3 * (x - 5) ** 2 if curved else 0) + rng.normal(0, 1.5, N)
    row = IndexedExperiment(
        experiment_id="A1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="## A1",
        family="linear_regression",
        exposure=["x"],
        outcome=["y"],
        covariates=["c"],
    )
    return Analysis(row=row, frame=pd.DataFrame({"y": y, "x": x, "c": c}), levels={}, seed=1)


def test_the_practical_change_is_the_hc3_contrast_of_the_slope_over_the_distance():
    analysis = _analysis(curved=False)
    found = practical_scale(analysis, estimate(analysis))
    frame = analysis.frame
    fit = smf.ols("y ~ x + c", frame).fit(cov_type="HC3", use_t=True)
    q1, q3 = np.percentile(frame.x, [25, 75])
    distances = {"interquartile": q3 - q1, "one_sd": frame.x.std(ddof=1)}
    assert [c["id"] for c in found["contrasts"]] == list(distances)
    for contrast in found["contrasts"]:
        distance = distances[contrast["id"]]
        by_contrast = fit.t_test(np.array([0.0, distance, 0.0]))
        low, high = by_contrast.conf_int(alpha=0.05)[0]
        # the quartiles pass through the firewall's operation at six significant figures
        assert contrast["value"] == pytest.approx(float(by_contrast.effect[0]), rel=1e-4)
        assert contrast["ci_low"] == pytest.approx(low, rel=1e-4)
        assert contrast["ci_high"] == pytest.approx(high, rel=1e-4)
    assert "p_value" not in found["contrasts"][0]


def test_a_straight_line_has_means_and_a_squared_term_that_match_the_formula_interface():
    analysis = _analysis(curved=False)
    found = exposure_shape(analysis)
    frame = analysis.frame.assign(part=pd.qcut(analysis.frame.x, 5, labels=False).astype(str))
    fit = smf.ols("y ~ C(part) + c", frame).fit(cov_type="HC3", use_t=True)
    for part in found["parts"]:
        counterfactual = frame.assign(part=str(part["part"] - 1))
        row = np.asarray(dmatrix(fit.model.data.model_spec, counterfactual)).mean(axis=0)
        by_part = fit.t_test(row)
        low, high = by_part.conf_int(alpha=0.05)[0]
        assert part["mean"] == pytest.approx(float(by_part.effect[0]), abs=1e-9)
        assert part["ci_low"] == pytest.approx(low, abs=1e-9)
        assert part["ci_high"] == pytest.approx(high, abs=1e-9)
        assert part["n"] == N // 5
    squared = smf.ols("y ~ x + I(x**2) + c", frame).fit(cov_type="HC3", use_t=True)
    line = found["straight_line"]
    assert line["squared_coefficient"] == pytest.approx(squared.params["I(x ** 2)"], abs=1e-9)
    assert line["p_value"] == pytest.approx(squared.pvalues["I(x ** 2)"], abs=1e-9)
    assert line["departs"] is False


def test_a_planted_curve_is_found_by_the_check_and_a_small_fifth_is_a_gap():
    analysis = _analysis(curved=True)
    assert exposure_shape(analysis)["straight_line"]["departs"] is True
    small = Analysis(row=analysis.row, frame=analysis.frame.iloc[:20], levels={}, seed=1)
    assert exposure_shape(small)["status"] == "gap"


def test_a_describing_finding_gives_each_group_mean_with_its_t_interval():
    rng = np.random.default_rng(5)
    groups = {"coast": rng.normal(68.8, 9, 60), "upper": rng.normal(64.5, 9, 45)}
    table = {
        "chart_key": "table_one",
        "data": {
            "hypotheses": {
                "H1": {
                    "groups": [
                        {
                            "label": label,
                            "columns": [
                                {
                                    "column": "y",
                                    "n": len(v),
                                    "mean": {"abs": abs(float(v.mean())), "negative": False},
                                    "sd": float(v.std(ddof=1)),
                                }
                            ],
                        }
                        for label, v in groups.items()
                    ]
                }
            }
        },
    }
    found = group_estimates({"tables_and_figures": [table]}, "H1", "y")
    for got, (label, values) in zip(found, groups.items(), strict=True):
        low, high = stats.ttest_1samp(values, 0).confidence_interval(0.95)
        assert (got.label, got.n, got.computations) == (label, len(values), "computed once")
        assert got.value == pytest.approx(values.mean(), abs=1e-9)
        assert (got.ci_low, got.ci_high) == (
            pytest.approx(low, abs=1e-9),
            pytest.approx(high, abs=1e-9),
        )
