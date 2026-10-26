import pytest

from logos_execution import judge_rules
from logos_execution.judge_rules import judge_all, judge_row, negative_control_failed
from tests import builders as b

MAX_SHARE = 0.2


def verdict(exp, hyp, result, p_adj=None):
    return judge_row(exp, hyp, result, p_adj, MAX_SHARE)


# -- Holm ---------------------------------------------------------------------------------


def test_holm_adjusts_in_p_order_and_keeps_input_order():
    adjusted = judge_rules.holm([0.04, 0.01, 0.03])
    assert adjusted == pytest.approx([0.06, 0.03, 0.06])


def test_holm_never_decreases_along_the_sorted_p_values():
    adjusted = judge_rules.holm([0.001, 0.02, 0.021, 0.5])
    assert adjusted == pytest.approx([0.004, 0.06, 0.06, 0.5])


def test_holm_caps_at_one():
    assert judge_rules.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])


def test_holm_of_nothing_is_nothing():
    assert judge_rules.holm([]) == []


def test_metric_sets_do_not_overlap():
    assert not judge_rules.SIGNED_METRICS & judge_rules.UNSIGNED_METRICS


# -- not tested ---------------------------------------------------------------------------


def test_a_row_the_runner_did_not_compute_is_not_tested():
    v, reason, flags = verdict(b.experiment(), b.hypothesis(), b.not_computed())
    assert (v, reason, flags) == ("not_tested", "not_computed", [])


@pytest.mark.parametrize("reason", ["design_unsupported", "design_invalid"])
def test_a_design_row_that_is_not_computed_is_not_tested_and_keeps_its_reason(reason):
    result = b.not_computed(reason=reason)
    judged = judge_all([b.experiment()], [b.hypothesis()], [result], MAX_SHARE)[0]
    assert judged.verdict == "not_tested"
    assert judged.result.reason == reason


def test_a_missing_runner_row_is_not_tested():
    assert verdict(b.experiment(), b.hypothesis(), None)[:2] == ("not_tested", "no_result")


def test_a_failed_negative_control_makes_the_row_not_tested():
    result = b.row(negative_control=b.control(k=20, n_significant=5))
    assert verdict(b.experiment(), b.hypothesis(), result)[:2] == (
        "not_tested",
        "negative_control_failed",
    )


def test_a_negative_control_at_the_limit_passes():
    assert not negative_control_failed(b.control(k=20, n_significant=4), MAX_SHARE)
    assert negative_control_failed(b.control(k=20, n_significant=5), MAX_SHARE)


def test_no_negative_control_or_k_zero_never_fails():
    assert not negative_control_failed(None, MAX_SHARE)
    assert not negative_control_failed(b.control(k=0, n_significant=0), MAX_SHARE)


def test_a_control_with_fewer_runs_than_required_never_fails_the_row():
    control = b.control(k=5, n_significant=5)
    assert not negative_control_failed(control, MAX_SHARE, required_k=20)
    result = b.row(negative_control=control)
    assert judge_row(b.experiment(), b.hypothesis(), result, None, MAX_SHARE, 20)[0] == "supported"


def test_an_incomplete_or_missing_control_gives_a_gap_for_a_primary_row():
    experiments = [b.experiment("E1"), b.experiment("E2"), b.experiment("E3", role="secondary")]
    rows = [
        b.row("E1", negative_control=b.control(k=5, n_significant=0)),
        b.row("E2"),
        b.row("E3"),
    ]
    judged = judge_all(experiments, [b.hypothesis()], rows, MAX_SHARE, 20)
    assert judge_rules.incomplete_control_gaps(judged, 20) == [
        "judge: E1 negative control incomplete",
        "judge: E2 negative control incomplete",
    ]
    assert judge_rules.incomplete_control_gaps(judged, 0) == []


def test_a_split_mismatch_makes_every_row_not_tested():
    judged = judge_all(
        [b.experiment("E1")], [b.hypothesis()], [b.row("E1")], MAX_SHARE, split_mismatch=True
    )
    assert (judged[0].verdict, judged[0].reason) == ("not_tested", "split_mismatch")


def test_a_row_without_a_hypothesis_is_not_tested():
    assert verdict(b.experiment(), None, b.row())[:2] == ("not_tested", "no_hypothesis")


# -- prediction near zero -----------------------------------------------------------------


def equivalence_row(low90, high90, p=0.5):
    return b.row(est=b.estimate(0.0, -1, 1, p, ci90_low=low90, ci90_high=high90))


def test_equivalence_is_supported_when_the_90_interval_lies_inside_the_margin():
    hyp = b.hypothesis(prediction="≈ 0", equivalence_margin=0.3)
    v, reason, flags = verdict(b.experiment(), hyp, equivalence_row(-0.2, 0.2))
    assert (v, reason, flags) == ("supported", "equivalent_within_margin", [])


def test_equivalence_needs_the_whole_interval_strictly_inside():
    hyp = b.hypothesis(prediction="≈ 0", equivalence_margin=0.3)
    assert verdict(b.experiment(), hyp, equivalence_row(-0.3, 0.2))[0] == "insufficient"


def test_equivalence_with_a_significant_difference_is_not_supported():
    hyp = b.hypothesis(prediction="≈ 0", equivalence_margin=0.3)
    v, reason, _ = verdict(b.experiment(), hyp, equivalence_row(-0.6, 0.6, p=0.01))
    assert (v, reason) == ("not_supported", "differs_from_zero")


def test_equivalence_uses_the_adjusted_p_value():
    hyp = b.hypothesis(prediction="≈ 0", equivalence_margin=0.3)
    result = equivalence_row(-0.6, 0.6, p=0.01)
    assert verdict(b.experiment(), hyp, result, p_adj=0.08)[0] == "insufficient"


def test_equivalence_without_a_margin_is_insufficient_and_flagged():
    hyp = b.hypothesis(prediction="≈ 0")
    v, reason, flags = verdict(b.experiment(sesoi=None), hyp, equivalence_row(-0.1, 0.1))
    assert (v, reason, flags) == ("insufficient", "no_margin", ["no_sesoi"])


def test_equivalence_with_a_margin_is_not_flagged_for_a_missing_sesoi():
    hyp = b.hypothesis(prediction="≈ 0", equivalence_margin=0.3)
    flags = verdict(b.experiment(sesoi=None), hyp, equivalence_row(-0.1, 0.1))[2]
    assert "no_sesoi" not in flags


# -- directional prediction on a signed metric --------------------------------------------


def test_a_positive_prediction_is_supported_by_a_significant_positive_interval():
    result = b.row(est=b.estimate(0.5, 0.3, 0.7, 0.001))
    assert verdict(b.experiment(), b.hypothesis("H1", "> 0"), result)[:2] == (
        "supported",
        "p_and_direction",
    )


def test_a_negative_prediction_is_supported_by_a_significant_negative_interval():
    result = b.row(est=b.estimate(-0.5, -0.7, -0.3, 0.001))
    hyp = b.hypothesis("H1", "< 0", falsify={"text": "t", "zone": [0.0, None], "unit": "u"})
    assert verdict(b.experiment(), hyp, result)[:2] == ("supported", "p_and_direction")


def test_a_directional_row_needs_the_interval_wholly_on_the_predicted_side():
    result = b.row(est=b.estimate(0.5, -0.1, 1.1, 0.001))
    assert verdict(b.experiment(), b.hypothesis(), result)[0] == "insufficient"


def test_a_directional_row_needs_the_estimate_to_reach_the_sesoi():
    result = b.row(est=b.estimate(0.1, 0.05, 0.9, 0.001))
    assert verdict(b.experiment(sesoi=0.2), b.hypothesis(), result)[0] == "insufficient"


def test_a_directional_row_without_a_sesoi_needs_only_p_and_direction():
    result = b.row(est=b.estimate(0.1, 0.05, 0.15, 0.001))
    v, _, flags = verdict(b.experiment(sesoi=None), b.hypothesis(), result)
    assert v == "supported" and flags == ["no_sesoi"]


def test_a_directional_row_is_not_supported_when_p_is_not_below_alpha():
    result = b.row(est=b.estimate(0.5, 0.3, 0.7, 0.06))
    assert verdict(b.experiment(), b.hypothesis(), result)[0] == "insufficient"


def test_a_directional_row_is_trivial_when_the_interval_lies_inside_the_sesoi():
    result = b.row(est=b.estimate(0.05, -0.1, 0.15, 0.4))
    assert verdict(b.experiment(sesoi=0.2), b.hypothesis(), result)[:2] == (
        "trivial",
        "interval_inside_sesoi",
    )


def test_an_interval_wholly_in_the_falsify_zone_is_not_supported():
    result = b.row(est=b.estimate(-0.5, -0.9, -0.1, 0.4))
    assert verdict(b.experiment(), b.hypothesis(), result)[:2] == (
        "not_supported",
        "falsify_zone",
    )


def test_a_point_estimate_in_the_zone_with_an_interval_across_its_edge_is_not_enough():
    result = b.row(est=b.estimate(-0.5, -1.5, 0.5, 0.4))
    assert verdict(b.experiment(), b.hypothesis(), result)[:2] == ("insufficient", "inconclusive")


def test_an_open_ended_falsify_zone_contains_a_far_value():
    hyp = b.hypothesis("H1", "> 0", falsify={"text": "t", "zone": [None, 0.1], "unit": "u"})
    result = b.row(est=b.estimate(-9.0, -12.0, -6.0, 0.4))
    assert verdict(b.experiment(), hyp, result)[1] == "falsify_zone"


def test_a_significant_opposite_effect_outside_the_zone_is_not_supported():
    hyp = b.hypothesis("H1", "> 0", falsify={"text": "t", "zone": [-5.0, -4.0], "unit": "u"})
    result = b.row(est=b.estimate(-0.5, -0.7, -0.3, 0.001))
    assert verdict(b.experiment(), hyp, result)[:2] == ("not_supported", "opposite_direction")


def test_a_wrong_side_estimate_that_is_not_significant_is_insufficient():
    hyp = b.hypothesis("H1", "> 0", falsify={"text": "t", "zone": [-5.0, -4.0], "unit": "u"})
    result = b.row(est=b.estimate(-0.5, -1.5, 0.5, 0.4))
    assert verdict(b.experiment(), hyp, result)[:2] == ("insufficient", "inconclusive")


# -- not equal to zero, or an unsigned metric ---------------------------------------------


def test_a_nonzero_prediction_accepts_either_sign():
    result = b.row(est=b.estimate(-0.5, -0.7, -0.3, 0.001))
    assert verdict(b.experiment(), b.hypothesis("H1", "!= 0"), result)[:2] == (
        "supported",
        "p_and_size",
    )


def test_a_nonzero_prediction_is_trivial_when_the_interval_stays_below_the_sesoi():
    result = b.row(est=b.estimate(-0.1, -0.15, -0.05, 0.001))
    assert verdict(b.experiment(sesoi=0.2), b.hypothesis("H1", "!= 0"), result)[:2] == (
        "trivial",
        "interval_below_sesoi",
    )


def test_a_nonzero_prediction_is_insufficient_when_neither_significant_nor_small():
    result = b.row(est=b.estimate(0.3, -0.5, 1.1, 0.4))
    assert verdict(b.experiment(sesoi=0.2), b.hypothesis("H1", "!= 0"), result)[:2] == (
        "insufficient",
        "inconclusive",
    )


def test_a_nonzero_prediction_without_a_sesoi_needs_only_p():
    result = b.row(est=b.estimate(0.01, 0.005, 0.02, 0.001))
    v, _, flags = verdict(b.experiment(sesoi=None), b.hypothesis("H1", "!= 0"), result)
    assert v == "supported" and flags == ["no_sesoi"]


@pytest.mark.parametrize("metric", sorted(judge_rules.UNSIGNED_METRICS))
def test_an_unsigned_metric_is_judged_on_size_for_a_nonzero_prediction(metric):
    result = b.row(est=b.estimate(0.3, 0.2, 0.5, 0.001, metric=metric))
    hyp = b.hypothesis("H1", "!= 0")
    assert verdict(b.experiment(sesoi=0.1), hyp, result)[:2] == ("supported", "p_and_size")


@pytest.mark.parametrize("prediction", ["> 0", "< 0"])
def test_a_directional_prediction_on_an_unsigned_metric_is_never_supported(prediction):
    result = b.row(est=b.estimate(0.3, 0.2, 0.5, 0.001, metric="cramers_v"))
    hyp = b.hypothesis("H1", prediction)
    assert verdict(b.experiment(sesoi=0.1), hyp, result)[:2] == ("insufficient", "no_direction")


def test_an_unsigned_metric_is_trivial_when_the_interval_top_is_below_the_sesoi():
    result = b.row(est=b.estimate(0.02, 0.0, 0.05, 0.4, metric="cramers_v"))
    assert verdict(b.experiment(sesoi=0.1), b.hypothesis("H1", "!= 0"), result)[:2] == (
        "trivial",
        "interval_below_sesoi",
    )


def test_an_unsigned_metric_needs_the_estimate_to_reach_the_sesoi():
    result = b.row(est=b.estimate(0.05, 0.02, 0.2, 0.001, metric="eta_squared"))
    assert verdict(b.experiment(sesoi=0.1), b.hypothesis("H1", "!= 0"), result)[0] == "insufficient"


def test_a_metric_in_neither_set_is_judged_as_unsigned():
    result = b.row(est=b.estimate(0.3, 0.2, 0.5, 0.001, metric="something_new"))
    assert verdict(b.experiment(sesoi=0.1), b.hypothesis("H1", "!= 0"), result)[0] == "supported"


# -- flags --------------------------------------------------------------------------------


def test_a_row_without_a_sesoi_is_flagged():
    result = b.row(est=b.estimate(0.5, 0.3, 0.7, 0.001))
    assert verdict(b.experiment(sesoi=None), b.hypothesis(), result)[2] == ["no_sesoi"]


def test_a_variant_that_changes_significance_marks_the_row_not_robust():
    variant = b.variant(b.estimate(0.5, -0.1, 1.1, 0.2))
    result = b.row(variants=[variant])
    assert verdict(b.experiment(), b.hypothesis(), result)[2] == ["not_robust"]


def test_a_variant_that_flips_the_sign_marks_the_row_not_robust():
    variant = b.variant(b.estimate(-0.5, -0.7, -0.3, 0.001), "rank_family")
    result = b.row(variants=[variant])
    assert "not_robust" in verdict(b.experiment(), b.hypothesis(), result)[2]


def test_a_variant_with_the_same_conclusion_keeps_the_row_robust():
    variant = b.variant(b.estimate(0.4, 0.2, 0.6, 0.01), "winsorized")
    result = b.row(variants=[variant])
    assert verdict(b.experiment(), b.hypothesis(), result)[2] == []


def test_two_non_significant_estimates_of_opposite_sign_agree():
    variant = b.variant(b.estimate(-0.1, -0.5, 0.3, 0.6), "winsorized")
    result = b.row(est=b.estimate(0.1, -0.3, 0.5, 0.6), variants=[variant])
    assert "not_robust" not in verdict(b.experiment(), b.hypothesis(), result)[2]


def test_a_variant_that_was_not_computed_does_not_count():
    uncomputed = b.VariantResult(variant="no_covariates", status="not_computed", reason="levels")
    result = b.row(variants=[uncomputed])
    assert verdict(b.experiment(), b.hypothesis(), result)[2] == []


def test_variants_are_compared_on_the_unadjusted_p_value():
    variant = b.variant(b.estimate(0.5, 0.3, 0.7, 0.04))
    result = b.row(est=b.estimate(0.5, 0.3, 0.7, 0.01), variants=[variant])
    assert "not_robust" not in verdict(b.experiment(), b.hypothesis(), result, p_adj=0.2)[2]


def test_a_bad_diagnostic_is_flagged():
    result = b.row(diagnostics=[b.bad_diagnostic()])
    assert verdict(b.experiment(), b.hypothesis(), result)[2] == ["bad_diagnostic"]


def test_a_good_diagnostic_is_not_flagged():
    good = b.DiagnosticResult(check="vif_above_10", value=2.0, bad=False)
    assert verdict(b.experiment(), b.hypothesis(), b.row(diagnostics=[good]))[2] == []


def test_a_fallback_is_flagged():
    result = b.row(fallback="not_converged")
    assert verdict(b.experiment(), b.hypothesis(), result)[2] == ["fallback_used"]


def test_flags_come_in_a_fixed_order():
    variant = b.variant(b.estimate(0.5, -0.1, 1.1, 0.2))
    result = b.row(variants=[variant], diagnostics=[b.bad_diagnostic()], fallback="separation")
    flags = verdict(b.experiment(sesoi=None), b.hypothesis(), result)[2]
    assert flags == ["not_robust", "bad_diagnostic", "no_sesoi", "fallback_used"]


# -- judge_all: Holm over primary rows ----------------------------------------------------


def estimates(*p_values):
    return [b.row(f"E{i}", b.estimate(0.5, 0.3, 0.7, p)) for i, p in enumerate(p_values, 1)]


def test_holm_adjusts_the_primary_rows_and_changes_a_verdict():
    experiments = [b.experiment(f"E{i}") for i in (1, 2, 3)]
    rows = estimates(0.04, 0.01, 0.03)
    judged = judge_all(experiments, [b.hypothesis()], rows, MAX_SHARE)
    assert [r.p_adjusted for r in judged] == pytest.approx([0.06, 0.03, 0.06])
    assert [r.verdict for r in judged] == ["insufficient", "supported", "insufficient"]


def test_the_adjusted_p_is_compared_with_the_own_alpha_of_the_row():
    experiments = [b.experiment("E1", alpha=0.1), b.experiment("E2")]
    judged = judge_all(experiments, [b.hypothesis()], estimates(0.04, 0.03), MAX_SHARE)
    assert [r.p_adjusted for r in judged] == pytest.approx([0.06, 0.06])
    assert [r.verdict for r in judged] == ["supported", "insufficient"]


def test_rows_that_are_not_computed_stay_out_of_the_holm_family():
    experiments = [b.experiment("E1"), b.experiment("E2")]
    rows = [estimates(0.04)[0], b.not_computed("E2")]
    judged = judge_all(experiments, [b.hypothesis()], rows, MAX_SHARE)
    assert judged[0].p_adjusted == pytest.approx(0.04)
    assert judged[1].p_adjusted is None and judged[1].verdict == "not_tested"


def test_secondary_and_exploratory_rows_keep_their_plain_p_value():
    experiments = [
        b.experiment("E1", role="primary"),
        b.experiment("E2", role="secondary"),
        b.experiment("E3", role="exploratory"),
        b.experiment("E4", role=None),
    ]
    judged = judge_all(experiments, [b.hypothesis()], estimates(0.04, 0.03, 0.02, 0.01), MAX_SHARE)
    assert [r.p_adjusted for r in judged] == pytest.approx([0.04, 0.03, 0.02, 0.01])
    assert [r.role for r in judged] == ["primary", "secondary", "exploratory", "exploratory"]


def test_a_row_whose_negative_control_failed_still_counts_in_the_holm_family():
    experiments = [b.experiment("E1"), b.experiment("E2")]
    rows = estimates(0.03, 0.01)
    rows[0] = rows[0].model_copy(update={"negative_control": b.control(20, 10)})
    judged = judge_all(experiments, [b.hypothesis()], rows, MAX_SHARE)
    assert judged[0].verdict == "not_tested"
    assert judged[1].p_adjusted == pytest.approx(0.02)


def test_rows_without_a_family_are_not_judged():
    experiments = [b.experiment("E1"), b.experiment("E2", family=None)]
    judged = judge_all(experiments, [b.hypothesis()], estimates(0.01), MAX_SHARE)
    assert [r.experiment_id for r in judged] == ["E1"]


def test_a_missing_runner_row_gives_a_not_tested_row_with_a_placeholder_result():
    judged = judge_all([b.experiment("E1")], [b.hypothesis()], [], MAX_SHARE)
    assert judged[0].verdict == "not_tested" and judged[0].reason == "no_result"
    assert judged[0].result.status == "not_computed"


def test_the_row_takes_the_first_hypothesis_the_run_holds():
    experiments = [b.experiment("E1", hypothesis_ids=["H9", "H2"])]
    hyps = [b.hypothesis("H1", "< 0"), b.hypothesis("H2", "> 0")]
    judged = judge_all(experiments, hyps, estimates(0.001), MAX_SHARE)
    assert judged[0].verdict == "supported"
    assert judged[0].hypothesis_ids == ["H9", "H2"]


def test_the_runner_numbers_pass_through_unchanged():
    rows = estimates(0.001)
    judged = judge_all([b.experiment()], [b.hypothesis()], rows, MAX_SHARE)
    assert judged[0].result == rows[0]


def agent_experiment(experiment_id="E1"):
    return b.experiment(experiment_id, family=None, method="a mean contrast", metric="m")


def test_an_agent_row_is_judged_from_the_runner_row_of_its_sealed_code():
    row = b.row("E1", b.estimate(0.5, 0.3, 0.7, 0.001), computed_by="sealed_agent_code")
    [judged] = judge_all([agent_experiment()], [b.hypothesis()], [row], MAX_SHARE)
    assert (judged.verdict, judged.reason) == ("supported", "p_and_direction")
    assert judged.result.computed_by == "sealed_agent_code"


def test_an_agent_row_without_sealed_code_is_not_tested_whatever_the_runner_returned():
    row = b.row("E1", b.estimate(0.5, 0.3, 0.7, 0.001))
    [judged] = judge_all(
        [agent_experiment()],
        [b.hypothesis()],
        [row],
        MAX_SHARE,
        unsealed={"E1": "calibration_failed"},
    )
    assert (judged.verdict, judged.reason) == ("not_tested", "not_computed")
    assert judged.result.reason == "calibration_failed" and judged.result.estimate is None


def test_a_row_with_a_method_but_a_family_is_not_an_agent_row():
    assert not judge_rules.is_agent_row(b.experiment(method="words"))
    assert judge_rules.is_agent_row(agent_experiment())
