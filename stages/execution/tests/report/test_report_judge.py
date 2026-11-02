import pytest
from logos_analysis.multiplicity import holm
from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.judge import (
    GATE_OPEN,
    flags,
    fork_verdict,
    judge,
    main_adjustment,
    next_step_after_flags,
    sesoi_sensitivity,
)
from tests.report import support as s


@pytest.fixture(autouse=True)
def _fit_snapshot(monkeypatch):
    """The judging of these tests rests on a snapshot whose data are fit."""
    fit = s.snapshot().model_copy(update={"fitness": "fit", "fitness_reasons": []})
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: fit)


def results_with(h1, h2=None, h3=None):
    return {
        "H1-main": s.result("H1-main", "H1", h1),
        "H2-main": s.result("H2-main", "H2", h2),
        "H3-main": s.result("H3-main", "H3", h3),
    }


def by_id(verdicts):
    return {v["hypothesis_id"]: v for v in verdicts}


def test_primary_supported_opens_the_gate_and_holm_adjusts_the_secondaries():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)  # margin 0.05: the interval is not inside it
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    assert verdicts["H1"]["verdict"] == "supported" and verdicts["H1"]["gate"] == "primary"
    assert verdicts["H1"]["p_adjusted"] == 0.001
    # Holm over p 0.03 and 0.04: the smaller is 2 * 0.03 = 0.06; the larger is max(0.06, 1 * 0.04).
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(0.06)
    assert verdicts["H3"]["p_adjusted"] == pytest.approx(0.06)
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(holm([0.03, 0.04])[0])
    assert verdicts["H2"]["gate"] == verdicts["H3"]["gate"] == "open"
    # Both raw p values are below 0.05, but neither adjusted p is: neither is supported.
    assert verdicts["H2"]["verdict"] == verdicts["H3"]["verdict"] == "inconclusive"


def test_a_secondary_that_survives_holm_is_supported():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.001)
    h3 = s.estimate(0.9, 0.6, 1.2, 0.02)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    # Holm: the smaller p 0.001 becomes 2 * 0.001 = 0.002; the larger stays 1 * 0.02.
    assert verdicts["H2"]["p_adjusted"] == pytest.approx(0.002)
    assert verdicts["H2"]["verdict"] == "supported"
    assert verdicts["H3"]["p_adjusted"] == pytest.approx(0.02)
    assert verdicts["H3"]["verdict"] == "supported"


def test_primary_inconclusive_closes_the_gate_even_for_a_tiny_secondary_p():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.0001)
    verdicts = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, h2, None)))
    assert verdicts["H1"]["verdict"] == "inconclusive"
    assert verdicts["H2"]["gate"] == "closed"
    assert "gate closed" in verdicts["H2"]["reason"]
    assert verdicts["H2"]["verdict"] != "supported"
    assert verdicts["H2"]["p_adjusted"] is None and verdicts["H2"]["p"] == 0.0001


@pytest.mark.parametrize(
    ("est", "verdict", "next_step"),
    [
        (s.SUPPORTED, "supported", "write_paper"),
        (s.TRIVIAL, "trivial", "write_paper"),
        (s.CONTRADICTED, "contradicted", "write_paper"),
        (s.EQUIVALENT, "equivalent", "write_paper"),
        (s.INCONCLUSIVE, "inconclusive", "collect_more_data"),
        (None, "not_computed", "revise_plan"),
    ],
)
def test_every_verdict_of_the_h1_table_is_reachable(est, verdict, next_step):
    [h1, *_] = judge(s.plan(), results_with(est))
    assert (h1["verdict"], h1["next_step"]) == (verdict, next_step)
    assert s.plan().hypotheses[0]["interpretation"][h1["row"]]["verdict"] == verdict


def test_no_estimate_gives_not_computed_with_the_reason():
    [h1, *_] = judge(s.plan(), results_with(None))
    assert h1["verdict"] == "not_computed"
    assert h1["p"] is None and h1["p_adjusted"] is None
    assert "did not converge" in h1["reason"]


def test_a_missing_result_is_not_computed():
    [h1, *_] = judge(s.plan(), {})
    assert h1["verdict"] == "not_computed" and "no result" in h1["reason"]


def test_placeholders_are_filled_with_three_significant_digits():
    est = s.estimate(0.81234, 0.61234, 1.01234, 0.0012345)
    [h1, *_] = judge(s.plan(), results_with(est))
    assert "0.812" in h1["statement"] and "[0.612, 1.01]" in h1["statement"]
    assert "0.00123" in h1["statement"] and "0.5" in h1["statement"]
    assert "{{" not in h1["statement"] and h1["unresolved"] == []


def test_an_unknown_placeholder_stays_as_written_and_is_listed():
    raw = s.plan_json()
    raw["hypotheses"][0]["interpretation"][0]["statement"] = "est {{ref:H1.estimate}} {{ref:H9.x}}"
    [h1, *_] = judge(AnalysisPlan.model_validate(raw), results_with(s.SUPPORTED))
    assert h1["statement"] == "est 0.8 {{ref:H9.x}}"
    assert h1["unresolved"] == ["H9.x"]


def test_a_fork_is_judged_by_its_own_p_with_no_gate():
    fork = s.result("H2-fork-1", "H2", s.estimate(0.1, 0.06, 0.14, 0.03), kind="fork")
    verdict = fork_verdict(s.plan(), fork)
    assert verdict["verdict"] == "supported"  # 0.03 < 0.05 with no adjustment
    assert verdict["gate"] == "none" and verdict["p_adjusted"] == 0.03
    assert verdict["experiment_id"] == "H2-fork-1"


def test_flags_follow_the_rules():
    main = s.result(
        "H1-main",
        "H1",
        s.SUPPORTED,
        diagnostics=[{"check": "vif_above_10", "value": 12.0, "bad": True}],
        permutation_p=0.2,
        fallback="rank_family",
    )
    fork = fork_verdict(s.plan(), s.result("H1-fork-1", "H1", s.INCONCLUSIVE, kind="fork"))
    other = fork_verdict(s.plan(), s.result("H2-fork-1", "H2", s.INCONCLUSIVE, kind="fork"))
    control = s.result("H1-nc", "H1", s.estimate(0.2, 0.1, 0.3, 0.01), kind="negative_control")
    got = flags("H1", "supported", main, [fork, other], control, 0.05)
    assert got == [
        "not_robust",
        "bad_diagnostic",
        "negative_control_associated",
        "permutation_disagrees",
        "fallback_used",
    ]


def test_a_fork_of_another_hypothesis_does_not_raise_not_robust():
    other = fork_verdict(s.plan(), s.result("H2-fork-1", "H2", s.INCONCLUSIVE, kind="fork"))
    main = s.result("H1-main", "H1", s.SUPPORTED)
    assert flags("H1", "supported", main, [other], None, 0.05) == []


def test_flags_are_empty_when_nothing_is_wrong():
    main = s.result("H1-main", "H1", s.SUPPORTED, permutation_p=0.0099)
    agree = fork_verdict(s.plan(), s.result("H1-fork-1", "H1", s.SUPPORTED, kind="fork"))
    control = s.result("H1-nc", "H1", s.estimate(0.0, -0.1, 0.1, 0.5), kind="negative_control")
    assert flags("H1", "supported", main, [agree], control, 0.05) == []


def test_an_uncomputed_fork_does_not_raise_not_robust():
    fork = fork_verdict(s.plan(), s.result("H1-fork-1", "H1", None, kind="fork"))
    main = s.result("H1-main", "H1", s.SUPPORTED)
    assert flags("H1", "supported", main, [fork], None, 0.05) == []


def test_a_verdict_behind_a_closed_gate_says_so_and_asks_for_a_new_test_only_when_its_p_is_low():
    low = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, s.estimate(0.1, 0.06, 0.14, 0.0001))))
    assert low["H2"]["verdict"] == "inconclusive" and low["H2"]["next_step"] == "replicate"
    assert low["H2"]["statement"].endswith("its p value was not judged.")
    high = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, s.estimate(0.1, -0.1, 0.3, 0.4))))
    assert high["H2"]["next_step"] != "replicate"
    opened = by_id(judge(s.plan(), results_with(s.SUPPORTED, s.estimate(0.1, 0.06, 0.14, 0.0001))))
    assert "not judged" not in opened["H2"]["statement"]


def test_a_fork_of_a_hypothesis_behind_a_closed_gate_is_judged_behind_it_too():
    # H2's main program: p 0.0001, but the primary is inconclusive, so the gate is closed.
    main = s.estimate(0.1, 0.06, 0.14, 0.0001)
    verdicts = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, main)))
    assert verdicts["H2"]["gate"] == "closed"
    fork = s.result("H2-fork-1", "H2", s.estimate(0.1, 0.06, 0.14, 0.0002), kind="fork")
    behind = fork_verdict(s.plan(), fork, gate="closed")
    assert behind["gate"] == "closed" and behind["p_adjusted"] is None
    # the same analysis choice gives the same verdict: no difference for not_robust to see
    assert behind["verdict"] == verdicts["H2"]["verdict"]
    assert "not_robust" not in flags("H2", verdicts["H2"]["verdict"], None, [behind], None, 0.05)
    # judged without the gate, the fork would disagree with its main program
    assert fork_verdict(s.plan(), fork)["verdict"] != verdicts["H2"]["verdict"]


def test_unequal_variance_is_reported_but_raises_no_flag():
    # the linear families use HC3 standard errors, which allow for unequal variance
    main = s.result(
        "H2-main",
        "H2",
        s.SUPPORTED,
        diagnostics=[{"check": "heteroscedasticity", "value": 1e-19, "bad": True}],
    )
    assert "bad_diagnostic" not in flags("H2", "supported", main, [], None, 0.05)
    worse = s.result(
        "H2-main",
        "H2",
        s.SUPPORTED,
        diagnostics=[
            {"check": "heteroscedasticity", "value": 1e-19, "bad": True},
            {"check": "vif_above_10", "value": 12.0, "bad": True},
        ],
    )
    assert "bad_diagnostic" in flags("H2", "supported", worse, [], None, 0.05)


def test_main_adjustment_is_the_factor_holm_applied_to_the_main_p():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    assert main_adjustment(verdicts["H1"]) == 1.0
    assert main_adjustment(verdicts["H2"]) == pytest.approx(2.0)
    closed = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, h2, h3)))
    assert main_adjustment(closed["H2"]) == 1.0


def test_a_fork_behind_an_open_gate_is_judged_at_the_adjustment_of_its_main_program():
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, h2, h3)))
    assert verdicts["H2"]["verdict"] == "inconclusive" and verdicts["H2"]["gate"] == "open"
    fork_result = s.result("H2-fork-1", "H2", h2, kind="fork")  # equal to H2-main
    unadjusted = fork_verdict(s.plan(), fork_result)
    fork = fork_verdict(
        s.plan(), fork_result, gate="open", adjustment=main_adjustment(verdicts["H2"])
    )
    assert unadjusted["verdict"] == "supported"  # the raw p 0.03 would disagree with its main
    assert fork["verdict"] == verdicts["H2"]["verdict"]
    assert fork["p_adjusted"] == pytest.approx(0.06) and fork["gate"] == "open"
    assert "not_robust" not in flags("H2", verdicts["H2"]["verdict"], None, [fork], None, 0.05)


def test_the_adjusted_p_of_a_fork_is_capped_at_one():
    fork = fork_verdict(
        s.plan(),
        s.result("H2-fork-1", "H2", s.estimate(0.1, 0.06, 0.14, 0.7), kind="fork"),
        gate="open",
        adjustment=3.0,
    )
    assert fork["p_adjusted"] == 1.0


def test_judge_results_gives_the_forks_of_an_open_gate_the_adjustment_of_their_main(monkeypatch):
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)
    results = results_with(s.SUPPORTED, h2, s.estimate(0.9, 0.6, 1.2, 0.04))
    results["H2-fork-1"] = s.result("H2-fork-1", "H2", h2, kind="fork")
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: s.plan())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    assert "not_robust" not in stored["flags"]["H2"]
    fork = next(v for v in stored["verdicts"] if v["experiment_id"] == "H2-fork-1")
    assert fork["verdict"] == "inconclusive"


def test_permutation_disagreement_is_not_raised_when_no_permutation_p_can_be_below_alpha():
    # 12 permutations cannot give a p below 1 / 13 = 0.077, so 0.1 against 0.001 is no evidence
    floor = 1 / 13
    main = s.result("H1-main", "H1", s.SUPPORTED, permutation_p=0.1, permutation_floor=floor)
    assert flags("H1", "supported", main, [], None, 0.05) == []
    deep = s.result("H1-main", "H1", s.SUPPORTED, permutation_p=0.1, permutation_floor=1 / 101)
    assert flags("H1", "supported", deep, [], None, 0.05) == ["permutation_disagrees"]


def test_a_fork_keeps_the_open_gate_of_its_main_when_holm_leaves_the_p_unchanged(monkeypatch):
    h2 = s.estimate(0.1, 0.06, 0.14, 0.01)
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)  # Holm over 0.01 and 0.04 leaves 0.04 as it is
    results = results_with(s.SUPPORTED, h2, h3)
    results["H3-fork-1"] = s.result("H3-fork-1", "H3", h3, kind="fork")
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: s.plan())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    main = next(v for v in stored["verdicts"] if v["experiment_id"] == "H3-main")
    assert main_adjustment(main) == 1.0
    fork = next(v for v in stored["verdicts"] if v["experiment_id"] == "H3-fork-1")
    assert fork["gate"] == "open" and fork["reason"] == GATE_OPEN


def test_a_fork_of_a_main_without_a_p_is_judged_under_the_gate_of_its_main():
    h3 = s.estimate(0.9, 0.6, 1.2, 0.04)
    verdicts = by_id(judge(s.plan(), results_with(s.SUPPORTED, None, h3)))
    assert verdicts["H2"]["gate"] == "open" and main_adjustment(verdicts["H2"]) == 1.0
    fork = fork_verdict(
        s.plan(),
        s.result("H2-fork-1", "H2", s.estimate(0.1, 0.06, 0.14, 0.03), kind="fork"),
        gate=verdicts["H2"]["gate"],
        adjustment=main_adjustment(verdicts["H2"]),
    )
    assert fork["gate"] == "open" and fork["reason"] == GATE_OPEN and fork["p_adjusted"] == 0.03


NEAR = s.estimate(0.5, 0.3, 0.8, 0.001)
FAR = s.estimate(3.0, 2.8, 3.2, 0.001)


def judged_with_sensitivity(monkeypatch, h1, plan=None):
    results = results_with(h1)
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan or s.plan())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    return by_id(stored["verdicts"])


def test_an_estimate_near_the_threshold_has_a_verdict_that_depends_on_it(monkeypatch):
    verdicts = judged_with_sensitivity(monkeypatch, NEAR)
    moved = verdicts["H1"]["sesoi_sensitivity"]
    # margin 0.5 -> 0.25 and 1.0: the interval [0.3, 0.8] is inside the doubled margin only
    assert moved == {
        "half": "supported",
        "double": "trivial",
        "half_sesoi": 0.25,
        "double_sesoi": 1.0,
        "stable": False,
    }
    assert verdicts["H1"]["verdict"] == "supported"
    assert verdicts["H1"]["verdict"] == by_id(judge(s.plan(), results_with(NEAR)))["H1"]["verdict"]


def test_an_estimate_far_from_the_threshold_has_a_stable_verdict(monkeypatch):
    verdicts = judged_with_sensitivity(monkeypatch, FAR)
    assert verdicts["H1"]["sesoi_sensitivity"] == {
        "half": "supported",
        "double": "supported",
        "half_sesoi": verdicts["H1"]["sesoi_sensitivity"]["half_sesoi"],
        "double_sesoi": verdicts["H1"]["sesoi_sensitivity"]["double_sesoi"],
        "stable": True,
    }
    moved = verdicts["H1"]["sesoi_sensitivity"]
    assert moved["double_sesoi"] == 4 * moved["half_sesoi"] > 0
    assert verdicts["H1"]["verdict"] == "supported"


def test_the_sensitivity_leaves_the_plan_and_every_other_verdict_as_they_are(monkeypatch):
    plan = s.plan()
    before = plan.model_dump_json()
    h2 = s.estimate(0.1, 0.06, 0.14, 0.03)
    results = results_with(s.SUPPORTED, h2, s.estimate(0.9, 0.6, 1.2, 0.04))
    judged = judge(plan, results)
    sesoi_sensitivity(plan, results, judged)
    assert plan.model_dump_json() == before
    assert judge(plan, results) == judged


def test_an_exploratory_or_not_computed_hypothesis_has_no_sensitivity(monkeypatch):
    verdicts = judged_with_sensitivity(monkeypatch, None)
    assert verdicts["H1"]["verdict"] == "not_computed"
    assert all("sesoi_sensitivity" not in v for v in verdicts.values())
    body = s.plan_json()
    body["hypotheses"][0]["label"] = "exploratory"
    verdicts = judged_with_sensitivity(monkeypatch, s.SUPPORTED, AnalysisPlan.model_validate(body))
    assert "sesoi_sensitivity" not in verdicts["H1"]


def test_a_plan_without_a_source_kind_still_runs(monkeypatch):
    rule = s.plan().hypotheses[0]["decision_rule"]
    assert "sesoi_source_kind" not in rule
    verdicts = judged_with_sensitivity(monkeypatch, s.SUPPORTED)
    assert verdicts["H1"]["verdict"] == "supported"


def _plan_with_fork(hid, **changes):
    raw = s.plan().model_dump(mode="json")
    hypothesis = next(h for h in raw["hypotheses"] if h["id"] == hid)
    hypothesis["decision_rule"]["metric"] = "linear_coefficient"
    program = {
        "exposure": ["x"],
        "outcome": ["y"],
        "transforms": [],
    }
    hypothesis["program"] = program
    fork = {**program, "experiment_id": f"{hid}-fork-1", **changes}
    raw["robustness"] = {hid: {"forks": [{"name": "f", "change": "c", "program": fork}]}}
    return AnalysisPlan.model_validate(raw)


def _fork(hid, estimate, metric):
    return s.result(f"{hid}-fork-1", hid, {**estimate, "metric": metric}, kind="fork")


def test_a_fork_with_another_metric_is_not_held_against_the_margin():
    plan = _plan_with_fork("H1")
    # inside the margin of the main program, on a rank scale that margin does not describe
    small = s.estimate(0.05, 0.03, 0.07, 0.001)
    verdict = fork_verdict(plan, _fork("H1", small, "a12_minus_half"))
    assert verdict["own_scale"] is True and verdict["verdict"] == "supported"
    assert "a12_minus_half" in verdict["statement"] and verdict["unresolved"] == []
    assert "not_robust" not in flags("H1", "supported", None, [verdict], None, 0.05)
    # positive control: the same number on the main metric is judged against the margin
    same = fork_verdict(plan, _fork("H1", small, "linear_coefficient"))
    assert "own_scale" not in same and same["verdict"] == "trivial"
    assert "not_robust" in flags("H1", "supported", None, [same], None, 0.05)


@pytest.mark.parametrize(
    "changes",
    [
        {"transforms": [{"into": None, "kind": "log", "levels": [], "variables": ["x"]}]},
        {"exposure": ["z"]},
        {"outcome": ["z"]},
    ],
)
def test_a_fork_that_changes_the_scale_of_a_variable_has_no_margin(changes):
    plan = _plan_with_fork("H1", **changes)
    small = s.estimate(0.05, 0.03, 0.07, 0.001)
    assert fork_verdict(plan, _fork("H1", small, "linear_coefficient"))["own_scale"] is True


def test_a_transform_of_another_column_keeps_the_margin():
    other = {"into": None, "kind": "log", "levels": [], "variables": ["w"]}
    plan = _plan_with_fork("H1", transforms=[other])
    small = s.estimate(0.05, 0.03, 0.07, 0.001)
    assert "own_scale" not in fork_verdict(plan, _fork("H1", small, "linear_coefficient"))


@pytest.mark.parametrize(
    ("main", "estimate", "raised"),
    [
        ("equivalent", (0.5, 0.3, 0.7, 0.001), True),  # main says none, the fork shows an effect
        ("supported", (0.05, -0.1, 0.2, 0.4), True),  # the fork does not show it
        ("supported", (-0.5, -0.7, -0.3, 0.001), True),  # the opposite sign
        ("equivalent", (0.05, -0.1, 0.2, 0.4), False),  # neither shows an effect
        ("trivial", (0.5, 0.3, 0.7, 0.001), False),  # both show an effect
        ("trivial", (0.05, -0.1, 0.2, 0.4), True),  # only the main program shows it
    ],
)
def test_a_fork_on_another_scale_is_compared_on_sign_and_p(main, estimate, raised):
    fork = fork_verdict(_plan_with_fork("H1"), _fork("H1", s.estimate(*estimate), "a12_minus_half"))
    assert ("not_robust" in flags("H1", main, None, [fork], None, 0.05)) is raised


def equivalence_plan():
    """The plan whose H2 predicts no effect beyond its margin: its supported row reads no p."""
    raw = s.plan_json()
    h2 = next(h for h in raw["hypotheses"] if h["id"] == "H2")
    h2["decision_rule"]["direction"] = "≈ 0"
    h2["interpretation"] = [
        {
            "verdict": "supported",
            "condition": {"equivalence_interval_within_sesoi": True},
            "statement": "The effect is equivalent to none.",
            "next_step": "write_paper",
        },
        {
            "verdict": "contradicted",
            "condition": {"equivalence_interval_outside_sesoi": True},
            "statement": "The effect is beyond the margin.",
            "next_step": "write_paper",
        },
        {
            "verdict": "inconclusive",
            "condition": {"otherwise": True},
            "statement": "The data do not settle it.",
            "next_step": "collect_more_data",
        },
        {
            "verdict": "not_computed",
            "condition": {"estimate_available": False},
            "statement": "No estimate.",
            "next_step": "revise_plan",
        },
    ]
    return AnalysisPlan.model_validate(raw)


INSIDE = s.estimate(0.0, -0.03, 0.03, 0.9)  # margin of H2 is 0.05
BEYOND = s.estimate(0.2, 0.15, 0.25, 0.0001)


def test_an_equivalence_verdict_behind_a_closed_gate_says_it_is_outside_the_family():
    verdicts = by_id(judge(equivalence_plan(), results_with(s.INCONCLUSIVE, INSIDE)))
    h2 = verdicts["H2"]
    assert verdicts["H1"]["verdict"] == "inconclusive" and h2["gate"] == "closed"
    assert h2["verdict"] == "supported"  # the word stays
    assert h2["p_adjusted"] is None and h2["outside_family"] is True
    assert "outside the family" in h2["reason"] and "outside the family" in h2["statement"]
    assert h2["next_step"] == "replicate"


def test_a_contradicted_equivalence_behind_a_closed_gate_is_outside_the_family_too():
    h2 = by_id(judge(equivalence_plan(), results_with(s.INCONCLUSIVE, BEYOND)))["H2"]
    assert (h2["verdict"], h2["next_step"], h2["outside_family"]) == (
        "contradicted",
        "replicate",
        True,
    )


def test_a_no_effect_hypothesis_reads_the_interval_of_level_one_minus_two_alpha():
    # the wider interval crosses the margin of 0.05 in both cases; the narrower one decides
    within = s.estimate(0.0, -0.06, 0.06, 0.9, low90=-0.04, high90=0.04)
    beyond = s.estimate(0.08, 0.04, 0.12, 0.001, low90=0.06, high90=0.10)
    for estimate, verdict in ((within, "supported"), (beyond, "contradicted")):
        h2 = by_id(judge(equivalence_plan(), results_with(s.SUPPORTED, estimate)))["H2"]
        assert h2["verdict"] == verdict
    crossing = s.estimate(0.08, 0.02, 0.14, 0.001, low90=0.04, high90=0.12)
    h2 = by_id(judge(equivalence_plan(), results_with(s.SUPPORTED, crossing)))["H2"]
    assert h2["verdict"] == "inconclusive"


def test_the_statement_of_a_row_can_name_the_equivalence_interval():
    raw = equivalence_plan().model_dump(mode="json", by_alias=True)
    h2 = next(h for h in raw["hypotheses"] if h["id"] == "H2")
    h2["interpretation"][0]["statement"] = "The interval is {{ref:H2.interval90}}."
    within = s.estimate(0.0, -0.06, 0.06, 0.9, low90=-0.04, high90=0.04)
    verdict = by_id(judge(AnalysisPlan.model_validate(raw), results_with(s.SUPPORTED, within)))
    assert "[-0.04, 0.04]" in verdict["H2"]["statement"]


def test_an_equivalence_verdict_behind_an_open_gate_is_unchanged():
    h2 = by_id(judge(equivalence_plan(), results_with(s.SUPPORTED, INSIDE)))["H2"]
    assert h2["gate"] == "open" and h2["next_step"] == "write_paper"
    assert "outside_family" not in h2


def test_a_verdict_that_reads_a_p_value_is_not_outside_the_family():
    h2 = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, s.estimate(0.1, 0.06, 0.14, 0.001))))[
        "H2"
    ]
    assert "outside_family" not in h2 and "outside the family" not in h2["statement"]


def flagged(flag_names, step="write_paper"):
    verdict = {"hypothesis_id": "H1", "next_step": step, "flags": flag_names}
    next_step_after_flags(verdict)
    return verdict


def test_a_negative_control_flag_changes_write_paper_to_revise_plan():
    got = flagged(["negative_control_associated"])
    assert got["next_step"] == "revise_plan"
    assert "negative_control_associated" in got["next_step_note"]
    assert "bias" in got["next_step_note"]


def test_a_not_robust_flag_changes_write_paper_to_replicate():
    got = flagged(["not_robust"])
    assert got["next_step"] == "replicate" and "not_robust" in got["next_step_note"]


def test_the_negative_control_wins_over_not_robust():
    assert flagged(["not_robust", "negative_control_associated"])["next_step"] == "revise_plan"


@pytest.mark.parametrize("flag_names", [[], ["bad_diagnostic"], ["permutation_disagrees"]])
def test_other_flags_leave_the_next_step(flag_names):
    got = flagged(flag_names)
    assert got["next_step"] == "write_paper" and "next_step_note" not in got


@pytest.mark.parametrize("step", ["collect_more_data", "replicate", "revise_plan"])
def test_a_step_other_than_write_paper_is_kept(step):
    got = flagged(["negative_control_associated", "not_robust"], step)
    assert got["next_step"] == step and "next_step_note" not in got


def test_judge_results_gives_a_flagged_supported_primary_a_next_step_other_than_the_paper(
    monkeypatch,
):
    results = results_with(s.SUPPORTED)
    results["H1-negative-control"] = s.result(
        "H1-negative-control",
        "H1",
        s.estimate(0.3, 0.1, 0.5, 0.001),
        kind="negative_control",
    )
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: s.plan())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    h1 = by_id(stored["verdicts"])["H1"]
    assert h1["verdict"] == "supported" and "negative_control_associated" in h1["flags"]
    assert h1["next_step"] == "revise_plan"


def test_a_sensitivity_limitation_costs_the_main_grade_one_point(monkeypatch):
    def grades(results):
        stored = {}
        monkeypatch.setattr(judging, "plan_of", lambda _ws: s.plan())
        monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
        monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
        judging.judge_results(None)
        return stored["verdicts"], stored["grades"]

    plain = results_with(s.SUPPORTED, s.estimate(0.1, 0.06, 0.14, 0.001))
    limited = {
        **plain,
        "H1-sensitivity": {
            "experiment_id": "H1-sensitivity",
            "hypothesis_id": "H1",
            "kind": "sensitivity",
            "sensitivity": {"status": "done", "limitation": "the tipping point is in the grid"},
        },
    }
    verdicts, before = grades(plain)
    verdicts_after, after = grades(limited)
    assert [v["verdict"] for v in verdicts] == [v["verdict"] for v in verdicts_after]
    assert after["H1-main"]["points"] == before["H1-main"]["points"] - 1
    assert after["H2-main"] == before["H2-main"]


def test_an_equivalent_verdict_that_a_closed_gate_gives_a_low_p_says_the_p_is_low():
    low = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, s.estimate(0.01, 0.002, 0.018, 1e-9))))
    assert low["H2"]["verdict"] == "equivalent" and low["H2"]["gate"] == "closed"
    assert low["H2"]["next_step"] == "replicate"
    assert "is below alpha" in low["H2"]["statement"] and "not below" not in low["H2"]["statement"]
    assert "1e-09" in low["H2"]["statement"]
    high = by_id(judge(s.plan(), results_with(s.INCONCLUSIVE, s.estimate(0.01, -0.01, 0.03, 0.4))))
    assert high["H2"]["verdict"] == "equivalent"
    assert high["H2"]["next_step"] == "write_paper"
    assert "is below alpha" not in high["H2"]["statement"]
    assert high["H2"]["statement"].endswith("its p value was not judged.")
