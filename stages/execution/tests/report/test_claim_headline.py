"""The headline of a claim: one sentence on the size against the margin and one on the strongest
reason to distrust it, built from the layers code already computed. The cases are shaped like the
saved live claims: a precise effect below the margin seen before, an unsettled effect with little
power, a supported effect with an open common cause."""

import pytest

from logos_execution.report import render
from logos_execution.report.assessment import assess
from logos_execution.report.headline import headline
from tests.report import scenario
from tests.report import support as s

COMPUTED = {"state": "computed", "code": None, "reason": None}
SEEN = {"earlier_runs": 1, "run_ids": ["r1"]}


def _estimate(value, low, high):
    return {"metric": "linear_coefficient", "value": value, "ci_low": low, "ci_high": high}


def _hypothesis(sesoi=1.0, direction="> 0", rivals=None):
    rule = {"direction": direction, "sesoi": sesoi, "metric": "linear_coefficient", "alpha": 0.05}
    return {"decision_rule": rule, "rivals": rivals or [], "claim_type": "association"}


def _read(word, estimate, hypothesis, needs=True, **verdict):
    layered = {"verdict": word, **verdict}
    state = COMPUTED if estimate is not None else {**COMPUTED, "state": "not_computed"}
    layered["assessment"] = assess(
        state,
        word,
        not_fresh=bool((verdict.get("not_fresh") or {}).get("earlier_runs")),
        rivals=hypothesis.get("rivals") or None,
        needs_margin=needs,
        unproven=verdict.pop("_unproven", None),
    )
    return layered, headline(layered, hypothesis, {"estimate": estimate})


def test_a_precise_effect_below_the_margin_reads_smaller_than_what_matters_and_seen_before():
    # adult2 H1: 0.672 [0.599, 0.744] against a margin of 1, a claim an earlier run unsealed
    layered, found = _read("trivial", _estimate(0.672, 0.599, 0.744), _hypothesis(), not_fresh=SEEN)
    assert layered["assessment"]["value"] == "unsupported"
    assert found["size"] == "below_margin" and found["limit"] == "seen_before"
    assert found["text"].startswith("The association is smaller than what matters.")
    assert "0.672" in found["text"] and "[0.599, 0.744]" in found["text"]
    assert "Seen before: 1 earlier run" in found["text"]
    # positive control: the headline and the assessment never disagree on the word inconclusive
    assert "inconclusive" not in found["text"]


def test_an_unsettled_effect_with_little_power_names_the_power_before_anything_else():
    # clinic6 H1: 0.185 [-0.302, 0.673] against 0.5, power 0.385, a claim seen before
    power = {"planned": 0.385, "realised": 0.385, "se": 0.25, "sesoi": 0.5}
    _, found = _read(
        "inconclusive",
        _estimate(0.185, -0.302, 0.673),
        _hypothesis(0.5),
        not_fresh=SEEN,
        realised_power=power,
    )
    assert found["size"] == "not_settled" and found["limit"] == "power"
    assert "had a 38% chance to detect an effect the size of the margin 0.5" in found["text"]
    # positive control: with enough power the next reason, a second look, leads
    enough = {**power, "realised": 0.95}
    _, other = _read(
        "inconclusive",
        _estimate(0.185, -0.302, 0.673),
        _hypothesis(0.5),
        not_fresh=SEEN,
        realised_power=enough,
    )
    assert other["limit"] == "seen_before"


def test_a_supported_effect_names_the_open_common_cause_first():
    rivals = [
        {"statement": "Unmeasured causes", "kind": "confounder", "columns": [], "handled": False},
        {"statement": "Income drives both", "kind": "confounder", "columns": ["income"],
         "handled": False},
        {"statement": "Age drives both", "kind": "confounder", "columns": ["age"], "handled": True},
    ]  # fmt: skip
    _, found = _read("supported", _estimate(2.3, 1.9, 2.7), _hypothesis(0.5, rivals=rivals))
    assert found["size"] == "above_margin" and found["limit"] == "association"
    assert "The association is larger than the margin of 0.5 that matters" in found["text"]
    assert "the design leaves open Income drives both (a common cause)" in found["text"]
    assert "Age drives both" not in found["text"]


def test_a_supported_effect_whose_interval_reaches_below_the_margin_is_not_settled():
    _, found = _read("supported", _estimate(0.8, 0.3, 1.3), _hypothesis(0.5))
    assert found["size"] == "not_settled"
    assert "do not settle whether it reaches the margin of 0.5" in found["text"]


def test_a_supported_effect_with_no_margin_shows_the_direction_only():
    _, found = _read("supported", _estimate(0.366, 0.349, 0.383), _hypothesis(None), needs=False)
    assert found["size"] == "direction"
    assert "do not say whether the size matters" in found["text"]


def test_a_number_computed_once_leads_with_that_whatever_the_verdict():
    _, found = _read(
        "supported", _estimate(2.3, 1.9, 2.7), _hypothesis(0.5), not_fresh=SEEN,
        _unproven="the second computation did not run",
    )  # fmt: skip
    assert found["limit"] == "second_path"
    assert "computed once: the second computation did not run" in found["text"]


def test_the_report_puts_the_headline_under_the_verdict_before_any_table():
    bundle, _ = scenario.bundle()
    first = bundle.verdicts[0]
    text = "The effect is smaller than what matters. Seen before: 1 earlier run."
    plain = render.results_md(bundle, s.plan())
    assert text not in plain  # positive control: the sentence comes from the headline only
    first["headline"] = {"size": "below_margin", "limit": "seen_before", "text": text}
    shown = render.results_md(bundle, s.plan())
    assert shown.index(f"  {text}") < shown.index("## Summary")
    assert shown.index("## What this study found") < shown.index(f"  {text}")


def test_a_log_odds_ratio_reads_as_an_odds_ratio_per_one_unit_of_the_exposure():
    # cont10 H2: education_num on income >50K, an association claim, a margin of 0.2565
    estimate = {
        "metric": "log_odds_ratio", "value": 0.3617, "ci_low": 0.3439, "ci_high": 0.3796,
    }  # fmt: skip
    hypothesis = _hypothesis(0.2565)
    hypothesis["decision_rule"]["metric"] = "log_odds_ratio"
    hypothesis["program"] = {
        "exposure": ["education_num"], "outcome": ["income"], "event_level": ">50K",
        "reference_level": None, "transforms": [],
    }  # fmt: skip
    _, found = _read("supported", estimate, hypothesis)
    assert found["size"] == "above_margin"
    assert found["text"].startswith(
        "The association is larger than the margin of 0.257 (an odds ratio of 1.29) that "
        "matters: the whole interval lies beyond it (estimate 0.362, 95% interval "
        "[0.344, 0.38]; read as the odds of income >50K are 1.44 times as high per one unit of "
        "education_num (95% interval [1.41, 1.46]))."
    )
    # positive control: without the program the numbers stay bare
    del hypothesis["program"]
    _, bare = _read("supported", estimate, hypothesis)
    assert "read as" not in bare["text"] and "1.44" not in bare["text"]


@pytest.mark.parametrize(
    ("program", "words"),
    [
        ({}, "0.71 units of hours per one unit of education"),
        (
            {"transforms": [{"kind": "zscore", "variables": ["education"]}]},
            "0.71 units of hours per one standard deviation of education",
        ),
        (
            {"reference_level": "no"},
            "0.71 units of hours for rows with education other than no against rows with no",
        ),
    ],
)
def test_a_linear_coefficient_reads_in_outcome_units_per_step_of_the_exposure(program, words):
    hypothesis = _hypothesis()
    hypothesis["program"] = {"exposure": ["education"], "outcome": ["hours"], **program}
    _, found = _read("trivial", _estimate(0.71, 0.633, 0.787), hypothesis)
    assert f"read as {words} (95% interval [0.633, 0.787])" in found["text"]


def test_only_a_causal_claim_whose_emulation_holds_is_called_an_effect():
    causal = {**_hypothesis(0.5), "claim_type": "causal"}
    _, found = _read("supported", _estimate(2.3, 1.9, 2.7), causal)
    assert found["text"].startswith("The effect is larger than the margin of 0.5")
    held = {"limitations": [{"kind": "emulation_not_held", "text": "no baseline"}]}
    _, emulation = _read("supported", _estimate(2.3, 1.9, 2.7), {**causal, "dag": held})
    assert emulation["text"].startswith("The association is larger")
    _, capped = _read("supported", _estimate(2.3, 1.9, 2.7), causal, claim_ceiling="association")
    assert capped["text"].startswith("The association is larger")


@pytest.mark.parametrize(
    ("word", "size"),
    [("contradicted", "opposite"), ("equivalent", "below_margin"), ("not_computed", "no_estimate")],
)
def test_each_verdict_gets_one_size(word, size):
    estimate = None if word == "not_computed" else _estimate(-0.6, -0.9, -0.3)
    _, found = _read(word, estimate, _hypothesis(0.5))
    assert found["size"] == size
