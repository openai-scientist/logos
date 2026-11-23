"""The diagnostic table operations against statsmodels, on a table with a planted outlier and a
residual spread that grows with the exposure. Every number is a count or a quantile of the rows;
no row leaves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from logos_contract.artifacts import DataCard
from logos_tables.relations import Rows, _part_rows
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import GLMInfluence, OLSInfluence

from logos_analysis.diagnose_op import form, influence, leverage, residuals, spread
from tests.helpers import _variable, experiment

SHA = "ab" * 32
ROWS = {"seed_sha256": SHA, "fractions": {"exploration": 0.6, "confirmation": 0.4}}
MIN_CELL = 5
OUTLIER = 40.0


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 500
    x = rng.uniform(0, 4, n)
    w = rng.normal(0, 1, n)
    group = rng.choice(["a", "b", "c"], n)
    y = 1.0 + 2.0 * x + 0.5 * w + rng.normal(0, 1, n) * (0.1 + 1.0 * x)
    frame = pd.DataFrame({"x": x, "w": w, "g": group, "y": y})
    # one planted outlier: the exploration row with the highest exposure
    explore = _part_rows(frame, Rows(**ROWS, parts=["exploration"]))
    frame.loc[explore["x"].idxmax(), "y"] += OUTLIER
    return frame


def _args(parts: list[str], **changes) -> dict:
    variables = [
        _variable("x", 0, "scale"),
        _variable("w", 1, "scale"),
        _variable("g", 2, "nominal", ["a", "b", "c"]),
        _variable("y", 3, "scale"),
    ]
    card = DataCard(
        title="t",
        n_rows=500,
        n_columns=4,
        source={"filename": "t.csv", "format": "csv", "sha256": SHA},
        variables=variables,
    )
    program = experiment(
        family="linear_regression", outcome=["y"], exposure=["x"], covariates=["w", "g"]
    )
    return {
        "program": program.model_dump(mode="json"),
        "card": card.model_dump(mode="json"),
        "rows": {**ROWS, "parts": parts},
        "outcomes": ["y"],
        "min_cell": MIN_CELL,
        **changes,
    }


@pytest.fixture(scope="module")
def reference():
    """statsmodels on the exploration rows: the same design, a plain OLS, the influence measures."""
    frame = _table()
    part = _part_rows(frame, Rows(**ROWS, parts=["exploration"]))
    design = pd.get_dummies(part[["x", "w", "g"]], columns=["g"], drop_first=True, dtype=float)
    exog = sm.add_constant(design.to_numpy())
    fit = sm.OLS(part["y"].to_numpy(), exog).fit()
    return frame, part, exog, fit, OLSInfluence(fit)


def _signed(found: dict) -> float:
    return -found["abs"] if found["negative"] else found["abs"]


def test_every_measure_matches_statsmodels(reference):
    frame, _, exog, fit, infl = reference
    n, p = exog.shape
    lev = leverage(frame, _args(["exploration"]))["leverage"]
    hat = infl.hat_matrix_diag
    assert (lev["n"], lev["p"]) == (n, p)
    assert lev["quantiles"]["median"] == pytest.approx(np.median(hat), rel=1e-8)
    assert lev["quantiles"]["p95"] == pytest.approx(np.quantile(hat, 0.95), rel=1e-8)
    assert lev["n_above"] == int((hat > 2 * p / n).sum()) and lev["convention"] == "2p/n"

    res = residuals(frame, _args(["exploration"]))["residuals"]
    student = infl.resid_studentized_external
    assert _signed(res["quantiles"]["p75"]) == pytest.approx(np.quantile(student, 0.75), rel=1e-8)
    assert res["n_beyond"] == int((np.abs(student) > 3).sum())

    inf = influence(frame, _args(["exploration"]))["influence"]
    cooks = infl.cooks_distance[0]
    assert inf["quantiles"]["p95"] == pytest.approx(np.quantile(cooks, 0.95), rel=1e-8)
    assert inf["n_above"] == int((cooks > 4 / n).sum())
    keep = np.ones(n, dtype=bool)
    keep[np.argsort(cooks)[-MIN_CELL:]] = False
    refit = sm.OLS(fit.model.endog[keep], exog[keep]).fit(cov_type="HC3", use_t=True)
    assert _signed(inf["estimate_after"]) == pytest.approx(refit.params[1], rel=1e-8)

    spr = spread(frame, _args(["exploration"]))["spread"]
    assert spr["heteroscedasticity"]["p_value"] == pytest.approx(
        het_breuschpagan(fit.resid, exog)[1], rel=1e-8
    )
    frm = form(frame, _args(["exploration"]))["form"]
    reset = linear_reset(fit, power=3, test_type="fitted", use_f=True)
    assert frm["reset"]["p_value"] == pytest.approx(float(reset.pvalue), rel=1e-8)


def test_the_planted_outlier_and_the_planted_spread_show(reference):
    frame, part, _, _, infl = reference
    res = residuals(frame, _args(["exploration"]))["residuals"]
    spr = spread(frame, _args(["exploration"]))["spread"]
    inf = influence(frame, _args(["exploration"]))["influence"]
    # the planted outlier is the most extreme studentized residual by far, and it counts beyond 3
    top = int(np.argmax(np.abs(infl.resid_studentized_external)))
    assert part.index[top] == part["x"].idxmax()
    assert abs(infl.resid_studentized_external[top]) > 5 and res["n_beyond"] >= 1
    assert inf["n_above"] >= 1
    # the spread of the residuals grows with the exposure, and so with the fitted value
    low, middle, high = (spr["by_fitted"][k] for k in ("low", "middle", "high"))
    assert low < middle < high and spr["ratio"] > 2
    # the answer names no row: no list, no index, no single largest value
    assert "max" not in res["quantiles"] and "max" not in inf["quantiles"]
    assert all(isinstance(v, int | float | str | bool | dict) for v in inf.values())


def test_the_outcome_reading_operations_refuse_any_part_but_the_exploration_rows(reference):
    frame = reference[0]
    for op in (residuals, influence, spread, form):
        for parts in (["confirmation"], ["exploration", "reserve"]):
            (found,) = op(frame, _args(parts)).values()
            assert found == {"reason": "exploration_rows_only"}
    # positive control: the same call on the exploration rows answers with numbers
    assert "reason" not in residuals(frame, _args(["exploration"]))["residuals"]
    # leverage reads no outcome value, so it answers on the confirmation rows
    assert "reason" not in leverage(frame, _args(["confirmation"]))["leverage"]


def test_a_logistic_regression_gives_deviance_residuals_and_glm_influence_like_statsmodels():
    frame = _table()
    rng = np.random.default_rng(3)
    event = rng.random(len(frame)) < 1 / (1 + np.exp(-(frame["x"] - 2 + 0.5 * frame["w"])))
    frame["b"] = np.where(event, "yes", "no")
    card = _args(["exploration"])["card"]
    card["variables"].append(_variable("b", 4, "nominal", ["no", "yes"]).model_dump(mode="json"))
    card["n_columns"] = 5
    program = experiment(
        family="logistic_regression",
        outcome=["b"],
        exposure=["x"],
        covariates=["w"],
        event_level="yes",
    )
    args = _args(
        ["exploration"], program=program.model_dump(mode="json"), card=card, outcomes=["b"]
    )
    part = _part_rows(frame, Rows(**ROWS, parts=["exploration"]))
    exog = sm.add_constant(part[["x", "w"]].to_numpy())
    glm = sm.GLM((part["b"] == "yes").to_numpy().astype(float), exog, family=sm.families.Binomial())
    glm = glm.fit()
    infl = GLMInfluence(glm)
    student = glm.resid_deviance / np.sqrt(1 - infl.hat_matrix_diag)

    res = residuals(frame, args)["residuals"]
    assert _signed(res["quantiles"]["p75"]) == pytest.approx(np.quantile(student, 0.75), rel=1e-5)
    assert res["n_beyond"] == int((np.abs(student) > 3).sum()) and "normality" not in res
    inf = influence(frame, args)["influence"]
    cooks = infl.cooks_distance[0]
    assert inf["quantiles"]["p95"] == pytest.approx(np.quantile(cooks, 0.95), rel=1e-5)
    assert inf["n_above"] == int((cooks > 4 / len(cooks)).sum())
    # the design hat values of leverage do not depend on the outcome
    assert leverage(frame, args)["leverage"]["p"] == 3
    for op in (spread, form):
        assert op(frame, args).popitem()[1]["reason"] == "unsupported"


def test_a_family_that_is_not_a_regression_has_the_fixed_reason_unsupported(reference):
    frame = reference[0]
    program = experiment(
        family="mean_difference", outcome=["y"], exposure=["g"], reference_level="a"
    )
    args = _args(["exploration"], program=program.model_dump(mode="json"))
    for op in (leverage, residuals, influence, spread, form):
        (found,) = op(frame, args).values()
        assert found["reason"] == "unsupported"
