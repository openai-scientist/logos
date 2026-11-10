"""The Brier score of each forecaster and the draft of the next study, both computed by code from
the lock, the verdicts and the candidates."""

import pytest
from logos_contract.artifacts import check_result_package
from logos_contract.handoff import ConfirmationTier, Forecast, LaneCandidate

from logos_execution.report.result_package import result_package
from logos_execution.report.student_loops import (
    NEXT_STUDY_LABEL,
    forecast_scores,
    next_study,
    validation_power,
)
from tests.report import scenario
from tests.report import support as s


def locked_with(*forecasts):
    return s.lock().model_copy(update={"forecasts": list(forecasts)})


def forecast(hid, probability, student=None):
    return Forecast(
        hypothesis_id=hid,
        probability=probability,
        reason="the cards agree on the sign",
        student_probability=student,
    )


# -- the scores --------------------------------------------------------------------------------


def test_a_student_forecast_of_point_nine_on_a_supported_verdict_scores_point_zero_one():
    bundle, p = scenario.bundle()
    assert {v["hypothesis_id"]: v["verdict"] for v in bundle.verdicts}["H1"] == "supported"
    found = forecast_scores(p["plan"], locked_with(forecast("H1", 0.6, 0.9)), bundle)
    by = {e["forecaster"]: e for e in found}
    assert by["student"]["brier"] == pytest.approx(0.01)
    assert by["model"]["brier"] == pytest.approx(0.16)
    assert by["student"]["probability"] == 0.9 and by["student"]["verdict"] == "supported"


def test_a_forecaster_that_gave_no_forecast_has_no_entry():
    bundle, p = scenario.bundle()
    found = forecast_scores(
        p["plan"], locked_with(forecast("H1", 0.6), forecast("H2", 0.4, 0.2)), bundle
    )
    assert [(e["forecaster"], e["hypothesis_id"]) for e in found] == [
        ("model", "H1"),
        ("model", "H2"),
        ("student", "H2"),
    ]


def test_a_verdict_that_settles_nothing_is_kept_unscored_with_its_reason():
    bundle, p = scenario.bundle()
    changed = [
        {**v, "verdict": "inconclusive"} if v["hypothesis_id"] == "H1" else v
        for v in bundle.verdicts
    ]
    bundle = bundle.model_copy(update={"verdicts": changed})
    [entry] = forecast_scores(p["plan"], locked_with(forecast("H1", 0.6)), bundle)
    assert "brier" not in entry and "inconclusive" in entry["reason"]


def test_a_lock_without_forecasts_gives_no_score():
    bundle, p = scenario.bundle()
    assert forecast_scores(p["plan"], locked_with(), bundle) == []


# -- the next study ----------------------------------------------------------------------------


def candidate(cid, tier, p_adjusted, *, hid="H1", test=None):
    card = {
        "id": cid,
        "kind": "screen",
        "exposure": "Age",
        "statement": f"{cid} is higher with higher Age",
        "confirmation": {"test": test or {"computed": True, "n": 1000, "p_one_sided": 0.01}},
    }
    return LaneCandidate(
        claim_key=f"age|jobsat|>0|{cid}",
        confirmation_tier=tier,
        details={
            "experiment_id": cid,
            "hypothesis_id": hid,
            "card": card,
            "p_adjusted": p_adjusted,
        },
    )


def draft(*candidates):
    bundle, p = scenario.bundle(candidates=list(candidates))
    return next_study(p["plan"], s.snapshot(), bundle)


def test_the_draft_names_the_candidate_with_the_highest_tier():
    found = draft(
        candidate("C1", ConfirmationTier.unsealed_touched, 0.001),
        candidate("C2", ConfirmationTier.reserve, 0.04),
        candidate("C3", ConfirmationTier.unsealed_untouched, 0.01),
    )
    assert found["candidate_id"] == "C2" and found["label"] == NEXT_STUDY_LABEL
    assert found["confirmation_tier"] == "reserve" and found["hypothesis_id"] == "H1"
    assert found["statement"] == "C2 is higher with higher Age"
    assert found["estimand"].startswith("association of ") and "Age" in found["estimand"]


def test_a_tie_in_tier_goes_to_the_smaller_adjusted_p_value():
    found = draft(
        candidate("C1", ConfirmationTier.reserve, 0.04),
        candidate("C2", ConfirmationTier.reserve, 0.01),
    )
    assert found["candidate_id"] == "C2"


def test_with_no_candidate_there_is_no_draft():
    assert draft() is None
    assert draft(candidate("C1", ConfirmationTier.reserve, 0.01)) is not None


def test_the_power_on_the_validation_source_follows_the_rows_and_the_test():
    plan, snapshot = s.plan(), s.snapshot()
    card = candidate("C1", ConfirmationTier.reserve, 0.01).details["card"]
    found = validation_power(plan, snapshot, "H1", card)
    assert found["status"] == "computed" and found["source_id"] == "validation"
    assert found["rows"] == 30903 and found["alpha"] == 0.05 and 0.9 < found["power"] <= 1
    # a test on as many rows as the source reproduces its own strength: p 0.05 gives power 0.5
    same = {"confirmation": {"test": {"computed": True, "n": 30903, "p_one_sided": 0.05}}}
    assert validation_power(plan, snapshot, "H1", same)["power"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("hid", "test", "words"),
    [
        ("H3", {"computed": True, "n": 1000, "p_one_sided": 0.01}, "names no validation source"),
        ("H1", {"computed": False}, "gave no number"),
        ("H1", {"computed": True, "n": 1000, "p_one_sided": 0.7}, "no effect in the candidate"),
    ],
)
def test_a_power_that_cannot_be_computed_says_why_and_gives_no_number(hid, test, words):
    found = validation_power(s.plan(), s.snapshot(), hid, {"confirmation": {"test": test}})
    assert found["status"] == "not_computed" and words in found["reason"]
    assert "power" not in found


def test_the_package_carries_both_fields_and_passes_its_check():
    bundle, p = scenario.bundle(candidates=[candidate("C1", ConfirmationTier.reserve, 0.01)])
    lock = locked_with(forecast("H1", 0.6, 0.9))
    package = result_package(p["plan"], lock, s.snapshot(), bundle, None)
    assert package is not None
    assert [e.forecaster for e in package.results.forecast_scores] == ["model", "student"]
    assert package.results.next_study.candidate_id == "C1"
    assert package.results.next_study.power.status == "computed"
    assert check_result_package(package) == []
    bare = result_package(
        p["plan"], s.lock(), s.snapshot(), scenario.bundle(candidates=[])[0], None
    )
    assert bare.results.forecast_scores == [] and bare.results.next_study is None
