"""The Bayesian correlated t against the corrected resampled t it shares its scale with."""

from types import SimpleNamespace

import pytest
from scipy import stats

from logos_execution.forks import Variant, checked_as, correlated_t


def test_the_posterior_of_a_known_case():
    post = correlated_t(0.02, 0.01, 9, 0.01)
    assert post["better"] == pytest.approx(stats.t.sf(-1.0, 9), abs=1e-12)
    assert post["worse"] == pytest.approx(stats.t.cdf(-3.0, 9), abs=1e-12)


def test_a_check_beside_the_plan_is_computed_again_as_it_ran():
    locked = {
        "adjust_for": ["age"], "decisions": {"groups": {"a": ["g"], "b": ["h"]}},
        "missing": {"primary": "fill_covariates"},
        "data": {"constraints": [{"kind": "weights"}, {"kind": "survey_design"}]},
    }  # fmt: skip
    protocol = SimpleNamespace(model_dump=lambda mode: __import__("copy").deepcopy(locked))

    def seen(id_, **plan):
        variant = Variant(id=id_, name=id_, change="", kind="run")
        return checked_as(protocol, variant, {"adjust_for": ["age"]} | plan)

    more = seen("rival:1", adjust_for=["age", "carat"], groups={"a": ["g", "r"], "b": ["h", "r"]})
    assert more["adjust_for"] == ["age", "carat"]
    assert more["decisions"]["groups"]["a"] == ["g", "r"]
    assert seen("unadjusted", adjust_for=[])["adjust_for"] == []
    assert seen("missing_handling_alternatives")["missing"]["primary"] == "complete_case"
    assert seen("unweighted")["data"]["constraints"] == [{"kind": "survey_design"}]
