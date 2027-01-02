"""The Bayesian correlated t against the corrected resampled t it shares its scale with."""

from types import SimpleNamespace

import pytest
from scipy import stats

from logos_execution.forks import Variant, checked_as, correlated_t, unrecorded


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


@pytest.mark.parametrize(("kind", "claim", "was", "now", "says"), [
    ("continuous", "associational", 0.161, (0.131, 0.114, 0.147),
     ["is 0.161 with", "0.131 with 1 recorded column held", "0.074"]),
    # the columns held equal took most of it: the two amounts stand side by side for a reader
    ("continuous", "associational", 0.3, (0.09, 0.05, 0.13),
     ["is 0.3 with", "0.09 with", "by 0.01 "]),
    ("binary", "associational", -0.2, (-0.1, -0.15, -0.06), ["by 2 percentage", "reached -4 per"]),
    ("continuous", "associational", 0.02, (0.01, -0.01, 0.02), None),  # too small to matter
    ("continuous", "associational", 0.161, (0.05, 0.03, 0.07), None),  # open already
    ("continuous", "causal", 0.161, (0.131, 0.114, 0.147), None),  # lots were drawn
])  # fmt: skip
def test_groups_that_chose_are_a_doubt_with_a_size(kind, claim, was, now, says):
    """1228-203330-5d39: 0.131 [0.114, 0.147] against 0.04, and "this does not prove" for answer."""
    N = SimpleNamespace
    protocol = N(estimand=N(claim=claim), adjust_for=["income"], data=N(outcome_kind=kind),
                 analysis=N(rule=N(sesoi=0.04)))  # fmt: skip
    held = N(estimate=now[0], interval=now[1:], interval_together=None)
    said = unrecorded(protocol, N(estimate=was), held)
    assert said is None if says is None else all(x in said for x in says)
    # read with other results, the answer rests on the wider range
    held.interval_together = (-0.2, 0.2)
    assert unrecorded(protocol, N(estimate=was), held) is None
