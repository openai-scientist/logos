"""Which quantity a node of the tree returns, as stored data, and the difference of two strata
against a closed form."""

import pytest
from scipy import stats

from logos_execution import quantity, tree
from logos_execution.tools.describe import difference
from logos_execution.workspace import put
from tests.support import world

INTERACTION = """
import statsmodels.formula.api as smf

def analyze(frame):
    m = smf.ols('quality ~ maintenance_hours * flag', data=frame).fit()
    est = m.params['maintenance_hours']
    lo, hi = m.conf_int().loc['maintenance_hours']
    return {'value': est, 'ci_low': lo, 'ci_high': hi, 'n_used': len(frame)}
"""
PROGRAM = {
    "experiment_id": "H1-main",
    "outcome": ["quality"],
    "exposure": ["maintenance_hours"],
    "covariates": ["age"],
    "population": [],
}


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("quantity"))


def test_the_returned_expression_is_read_from_the_code_and_the_tree_stores_it(w):
    ctx, ws = world.prepared(w)
    node = {
        "approach": "code",
        "code": INTERACTION,
        "code_sha256": "x",
        "estimate": {"value": 3.25, "ci_low": 2.9, "ci_high": 3.5, "n_used": 2003},
        "extra_columns": ["flag"],
        "estimand": "",
    }
    found = quantity.of_node(node, PROGRAM, {"part": "exploration"}, [])
    # the slope of the reference group, which the Engineer did not state: both facts are stored
    assert found["returned_expression"] == "est = m.params['maintenance_hours']"
    assert found["stated"] is None
    assert found["p_basis"] == quantity.P_INTERVAL
    assert found["frame_columns"] == ["age", "flag"]

    state = {"nodes": [], "stages": {}, "rows": {}, "language": "en", "chosen": [], "limits": []}
    state["nodes"].append(
        tree.new_node(
            state,
            stage=tree.INITIAL,
            kind=tree.DRAFT,
            hypothesis_id="H1",
            ran=True,
            ok=True,
            p_raw=0.01,
            estimate=node["estimate"],
            quantity=found,
        )
    )
    put(ws, tree.KEY, state)
    put(ws, "row_mode", "explore")
    shown = tree.research_tree(ws)["nodes"][0]
    assert shown["quantity"]["returned_expression"] == found["returned_expression"]
    assert "the Engineer did not state what it is" in shown["line"]


def test_a_registry_result_names_its_family_test():
    node = {
        "approach": "registry",
        "estimate": {"value": 1.0, "metric": "mean_difference", "n_used": 50},
    }
    found = quantity.of_node(node, {**PROGRAM, "reference_level": "no"}, {"part": "all"}, [])
    assert found["p_basis"] == quantity.P_REGISTRY
    assert found["metric"] == "mean_difference"
    assert found["reference"] == "no"


def test_the_difference_of_two_strata_is_the_welch_interval():
    first = {"value": 3.252, "ci_low": 2.936, "ci_high": 3.568, "se": 0.1612, "df": 1000.0}
    other = {"value": 3.132, "ci_low": 2.7, "ci_high": 3.56, "se": 0.2201, "df": 40.0}
    got = difference(first, other)
    # closed form: se = sqrt(se1^2 + se2^2); Welch-Satterthwaite df; t quantile at 0.975
    se = (0.1612**2 + 0.2201**2) ** 0.5
    assert got["value"] == pytest.approx(-0.120)
    assert got["se"] == pytest.approx(se)
    df = se**4 / (0.1612**4 / 1000.0 + 0.2201**4 / 40.0)
    half = stats.t.ppf(0.975, df) * se  # scipy's t quantile at the Welch-Satterthwaite df
    assert got["ci_low"] == pytest.approx(-0.120 - half)
    assert got["ci_high"] == pytest.approx(-0.120 + half)
