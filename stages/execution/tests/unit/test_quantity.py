"""The quantity a node of the tree returns is stored with the node, and the difference of two strata
agrees with an independent Welch test."""

import numpy as np
import pytest
from logos_contract.jobs import BundleDiagnostics, BundleEstimate, BundleResult, JobResult
from scipy import stats

from logos_execution import explore, quantity, tree
from logos_execution.tools.describe import difference
from logos_execution.workspace import put
from tests.support import world

#: Code that fits an interaction and returns the slope of the reference group, with the keys the
#: runner's harness requires of an estimate.
INTERACTION = """
import statsmodels.formula.api as smf

def analyze(frame):
    formula = "y ~ x * C(group) + s"
    m = smf.ols(formula, data=frame).fit()
    est = m.params['x']
    lo, hi = m.conf_int().loc['x']
    return {'value': est, 'ci_low': lo, 'ci_high': hi, 'ci90_low': lo, 'ci90_high': hi,
            'p_value': float(m.pvalues['x']), 'n_used': len(frame)}
"""
CODE_P = 0.0412


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("quantity"))


def _runner(_ctx, request, _settings):
    """The runner answers: diagnostics to a search job, an estimate to an explore job."""
    if request.bundle.purpose == "search":
        found = BundleResult(
            n_rows=600,
            diagnostics=BundleDiagnostics(
                outcome_cv_loss=1.0, converged=True, fold_failures=0, folds=5
            ),
        )
    else:
        found = BundleResult(
            n_rows=600,
            support="stated_by_code",
            estimate=BundleEstimate(
                value=0.5,
                ci_low=0.1,
                ci_high=0.9,
                ci90_low=0.2,
                ci90_high=0.8,
                n_used=300,
                p_value=CODE_P,
            ),
        )
    return JobResult(status="done", runner_version="t", bundle=found)


def test_a_node_of_own_code_stores_what_its_analyze_returns_and_the_test_of_its_p(w, monkeypatch):
    monkeypatch.setattr(explore, "_run_job", _runner)
    ctx, ws = world.prepared(w, params={"dataset": {"dataset_version_id": "dsv-1"}})
    put(ws, "row_mode", "explore")
    explore.start_tree(ctx, ws)
    shown = world.call(
        ctx, ws, "analyze", hypothesis_id="H1", code=INTERACTION, note="an interaction fit"
    )
    assert "error" not in shown, shown
    node = tree.node_of(tree.state(ws), shown["node_id"])
    stored = node["quantity"]
    # the slope of the reference group, read from the code: a difference would read `x:C(group)...`
    assert stored["returned_expression"] == "est = m.params['x']"
    assert stored["formula"] == "y ~ x * C(group) + s"
    assert stored["stated"] is None  # the Engineer named no estimand
    assert stored["p_basis"] == quantity.P_CODE
    assert node["p_raw"] == CODE_P
    assert tree.research_tree(ws)["nodes"][0]["quantity"] == stored


def test_the_difference_of_two_strata_is_the_welch_interval_of_scipy():
    rng = np.random.default_rng(7)
    first, other = rng.normal(3.25, 1.0, 400), rng.normal(3.1, 2.2, 45)
    as_estimate = lambda x: {  # noqa: E731 - a mean read as an estimate with its t law
        "value": float(x.mean()),
        "ci_low": 0.0,
        "ci_high": 1.0,
        "se": float(stats.sem(x)),
        "df": float(len(x) - 1),
    }
    got = difference(as_estimate(first), as_estimate(other))
    reference = stats.ttest_ind(other, first, equal_var=False)
    low, high = reference.confidence_interval(0.95)
    assert got["value"] == pytest.approx(other.mean() - first.mean())
    assert got["ci_low"] == pytest.approx(low)
    assert got["ci_high"] == pytest.approx(high)
