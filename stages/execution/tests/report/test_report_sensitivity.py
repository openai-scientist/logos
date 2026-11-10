"""The confounding sensitivity of the confirmatory results: its numbers are the calculator's, and
a result with no valid conversion says why."""

import math

import pytest
from logos_analysis.confounding import confounding_evalue as ratio_evalue
from logos_contract.artifacts import ExperimentResultPackage, check_result_package

from logos_execution import handoff
from logos_execution.report.evalue import Contrast, confounding_evalue
from logos_execution.report.result_package import result_package
from logos_execution.report.sensitivity import confounding_sensitivity
from logos_execution.workspace import lock_of, mapping, plan_of, snapshot_of
from tests.report import scenario
from tests.report import support as s
from tests.support import world

MAINS = {"H1-main", "H2-main", "H3-main"}


def sensitivity_of(hypothesis_id, compared=MAINS, **over):
    bundle, p = scenario.bundle(**over)
    return [
        e
        for e in confounding_sensitivity(p["plan"], bundle, compared)
        if e["hypothesis_id"] == hypothesis_id
    ]


def test_a_causal_confirmatory_result_carries_its_evalue_and_a_claim_that_is_not_causal_says_why():
    [h1] = sensitivity_of("H1")
    assert h1["status"] == "computed" and h1["comparison_id"] == "H1-main"
    assert h1["measure"] == "smd" and h1["evalue_point"] > 1 and h1["evalue_limit"] > 1
    assert "reason" not in h1
    [h3] = sensitivity_of("H3")
    assert h3["status"] == "not_computed"
    assert "not causal" in h3["reason"] and "evalue_point" not in h3
    # H2 is exploratory, so it has no entry.
    assert sensitivity_of("H2") == []


def test_a_gap_in_the_evalue_is_kept_with_its_reason_and_no_number():
    [h1] = sensitivity_of("H1", evalues={"H1": {"gap": "the exposure contrast could not be read"}})
    assert h1["status"] == "not_computed"
    assert h1["reason"] == "the exposure contrast could not be read"
    assert "evalue_point" not in h1 and "evalue_limit" not in h1


def test_a_metric_with_no_conversion_gives_a_reason_and_no_number():
    gap = confounding_evalue(s.estimate(1.5, 1.0, 2.0, 0.01, metric="cramers_v"), 2.0)
    assert gap is not None and "cramers_v" in gap["gap"]
    [h1] = sensitivity_of("H1", evalues={"H1": gap})
    assert h1["status"] == "not_computed" and "cramers_v" in h1["reason"]


def test_a_result_with_no_comparison_has_no_entry():
    assert sensitivity_of("H1", compared={"H3-main"}) == []
    assert len(sensitivity_of("H3", compared={"H3-main"})) == 1


@pytest.mark.parametrize("rare", [True, False])
def test_the_evalue_of_an_odds_ratio_is_the_calculators_value(rare):
    got = confounding_evalue(
        s.estimate(math.log(2), math.log(1.4), math.log(2.9), 0.01, metric="log_odds_ratio"),
        None,
        contrast=Contrast("b compared with a", 1.0, event_rate=0.05 if rare else 0.4),
    )
    want = ratio_evalue("or", 2.0, 1.4, 2.9, rare)
    assert got["measure"] == "or"
    assert got["point"] == pytest.approx(want.point, abs=1e-12)
    assert got["interval"] == pytest.approx(want.limit, abs=1e-12)


def test_an_asymmetric_interval_is_read_at_its_own_nearest_limit():
    # d = 0.5 with the limit nearest zero at 0.2 (outcome SD 2): the E-value of the interval is
    # that of the risk ratio exp(0.91 * 0.2), whatever the far limit.
    got = confounding_evalue(
        s.estimate(1.0, 0.4, 3.0, 0.01), 2.0, contrast=Contrast("b compared with a", 1.0)
    )
    want = ratio_evalue("rr", math.exp(0.91 * 0.5), math.exp(0.91 * 0.2), math.exp(0.91 * 1.5))
    assert got["measure"] == "smd"
    assert got["point"] == pytest.approx(want.point, abs=1e-12)
    assert got["interval"] == pytest.approx(want.limit, abs=1e-12)


def test_an_interval_that_does_not_hold_its_estimate_is_a_gap():
    got = confounding_evalue(
        s.estimate(2.0, 0.4, 1.0, 0.01), 2.0, contrast=Contrast("b compared with a", 1.0)
    )
    assert got is not None and "does not contain the estimate" in got["gap"]


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("sensitivity")))
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def built(ws, bundle=None) -> ExperimentResultPackage:
    package = result_package(
        plan_of(ws),
        lock_of(ws),
        snapshot_of(ws),
        bundle or handoff.build_bundle(ws),
        mapping(ws, "run_record"),
    )
    assert package is not None
    return package


def test_the_package_evalue_of_each_main_result_is_the_calculators_value(done):
    _, ws = done
    bundle = handoff.build_bundle(ws)
    package = built(ws, bundle)
    found = {e.hypothesis_id: e for e in package.results.confounding_sensitivity}
    result = next(r for r in bundle.confirmatory_results if r["hypothesis_id"] == "H1")
    low, value, high = (result["estimate"][k] for k in ("ci_low", "value", "ci_high"))
    sd = result["outcome_sd"]
    want = ratio_evalue(
        "rr",
        math.exp(0.91 * value / sd),
        math.exp(0.91 * low / sd),
        math.exp(0.91 * high / sd),
    )
    h1 = found["H1"]
    assert h1.status == "computed" and h1.comparison_id == "H1-main"
    assert h1.evalue_point == pytest.approx(want.point, rel=1e-6)
    assert h1.evalue_limit == pytest.approx(want.limit, rel=1e-6)
    # H2 is a claim of association: no number, and the reason says so.
    assert found["H2"].status == "not_computed" and "not causal" in found["H2"].reason
    assert found["H2"].evalue_point is None
    assert check_result_package(package) == []


def test_the_package_check_rejects_a_sensitivity_that_is_incomplete_or_points_nowhere(done):
    _, ws = done
    package = built(ws)
    # Positive control: the intact package passes.
    assert check_result_package(package) == []
    first, second = package.results.confounding_sensitivity[:2]
    broken = package.model_copy(deep=True)
    broken.results.confounding_sensitivity = [
        first.model_copy(update={"evalue_limit": None}),
        second.model_copy(update={"status": "not_computed", "reason": " "}),
        first.model_copy(update={"comparison_id": "nowhere"}),
    ]
    problems = " ".join(check_result_package(broken))
    assert "computed without an E-value" in problems
    assert "not computed without a reason" in problems
    assert "unknown comparison: nowhere" in problems
