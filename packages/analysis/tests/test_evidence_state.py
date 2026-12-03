import pytest

from logos_analysis.evidence_state import evidence_state
from logos_analysis.verdict import WEAK_UNSEALED, unsealed_before, weak_confirmation

COMPUTED = {"state": "computed", "code": None, "reason": None}


def refused(code: str) -> dict:
    return {"state": "not_computed", "code": code, "reason": "refused"}


@pytest.mark.parametrize(
    ("facts", "state", "code"),
    [
        (
            {
                "status": refused("not_posted"),
                "verdict": "not_computed",
                "computation": "not computed",
            },
            "not_tested",
            "not_posted",
        ),
        (
            {"status": None, "verdict": None, "computation": "not computed"},
            "not_tested",
            "not_posted",
        ),
        (
            {
                "status": {"state": "blind_end", "code": None, "reason": "stopped"},
                "verdict": "inconclusive",
                "computation": "not computed",
            },
            "not_tested",
            "blind_end",
        ),
        (
            {
                "status": refused("missing_variable"),
                "verdict": "not_computed",
                "computation": "not computed",
            },
            "execution_error",
            "missing_variable",
        ),
        (
            {"status": refused("error"), "verdict": "not_computed", "computation": "not computed"},
            "execution_error",
            "error",
        ),
        (
            {
                "status": COMPUTED,
                "verdict": "contradicted",
                "computation": "agreed",
                "bad_diagnostics": ["overlap"],
            },
            "diagnostics_failed",
            "bad_diagnostic",
        ),
        (
            {"status": COMPUTED, "verdict": "supported", "computation": "computed once"},
            "computed_once",
            "second_path_not_run",
        ),
        (
            {"status": COMPUTED, "verdict": "supported", "computation": "differs"},
            "computations_differ",
            "second_path_differs",
        ),
        (
            {
                "status": COMPUTED,
                "verdict": "inconclusive",
                "computation": "agreed",
                "power": {"realised": 0.2},
            },
            "not_enough_evidence",
            "inconclusive",
        ),
        (
            {
                "status": COMPUTED,
                "verdict": "inconclusive",
                "computation": "agreed",
                "power": {"realised": 0.9},
            },
            "not_enough_evidence",
            "inconclusive",
        ),
        (
            {
                "status": COMPUTED,
                "verdict": "supported",
                "computation": "agreed",
                "unsealed": True,
            },
            "not_enough_evidence",
            "confirmation_rows_unsealed",
        ),
        (
            {"status": COMPUTED, "verdict": "equivalent", "computation": "agreed"},
            "not_supported",
            "equivalent",
        ),
        (
            {"status": COMPUTED, "verdict": "contradicted", "computation": "agreed"},
            "contradicted",
            "contradicted",
        ),
        (
            {"status": COMPUTED, "verdict": "supported", "computation": "agreed"},
            "supported",
            "supported",
        ),
        # the planned test reads supported, an older rule assessed the claim inconclusive
        (
            {
                "status": COMPUTED,
                "verdict": "supported",
                "computation": "agreed",
                "assessment": {"value": "inconclusive", "codes": ["no_margin", "rivals_open"]},
            },
            "not_enough_evidence",
            "no_margin",
        ),
        # control: the claim assessed as supported keeps the state of the verdict
        (
            {
                "status": COMPUTED,
                "verdict": "supported",
                "computation": "agreed",
                "assessment": {"value": "supported", "codes": []},
            },
            "supported",
            "supported",
        ),
    ],
)
def test_the_state_and_cause_follow_the_facts_of_the_program(facts, state, code):
    found = evidence_state(experiment_id="h1-main", **facts)
    assert (found["state"], found["cause"]["code"]) == (state, code)
    assert found["cause"]["facts"]["experiment_id"] == "h1-main"


def test_an_inconclusive_state_reports_the_power_as_facts_and_cuts_on_none():
    planned = {"kind": "at_sesoi", "points": [{"power": 0.62, "type_m": 1.3}]}
    low, high = (
        evidence_state(
            status=COMPUTED,
            verdict="inconclusive",
            computation="agreed",
            power={"realised": realised},
            planned=planned,
        )
        for realised in (0.05, 0.95)
    )
    for found in (low, high):
        assert (found["state"], found["cause"]["code"]) == ("not_enough_evidence", "inconclusive")
        assert found["cause"]["facts"]["planned_power"] == planned
    assert (low["cause"]["facts"]["realised_power"], high["cause"]["facts"]["realised_power"]) == (
        0.05,
        0.95,
    )


def test_a_bad_diagnostic_names_the_checks():
    found = evidence_state(
        status=COMPUTED, verdict="supported", computation="agreed", bad_diagnostics=["overlap"]
    )
    assert found["cause"]["facts"]["diagnostics"] == ["overlap"]


@pytest.mark.parametrize(
    ("verdict", "held"),
    [
        (None, False),
        ({"not_fresh": {}}, False),
        ({"not_fresh": {"seen_runs": 1, "seen_run_ids": ["r1"]}}, True),
        ({"not_fresh": {"earlier_runs": 1, "run_ids": ["r1"]}}, True),
    ],
)
def test_rows_an_earlier_run_unsealed_hold_the_claim_exploratory_and_a_first_run_does_not(
    verdict, held
):
    hypothesis = {"split_choice": {"kind": "confirmatory", "power": 0.9}}
    assert unsealed_before(verdict) is held
    assert (weak_confirmation(hypothesis, unsealed_before(verdict)) == WEAK_UNSEALED) is held
