from management.research.package import BUNDLE, PLAN, manifest, report_md


def withheld_objects() -> dict:
    hypothesis = {
        "id": "H1",
        "statement": "More hours go with higher scores.",
        "program": {
            "experiment_id": "H1-main",
            "exposure": ["hours"],
            "outcome": ["score"],
            "family": "linear_regression",
            "covariates": [],
        },
        "decision_rule": {"sesoi": 1.0, "direction": "> 0"},
    }
    verdict = {
        "experiment_id": "H1-main",
        "hypothesis_id": "H1",
        "verdict": "supported",
        "execution_status": {"state": "computed"},
        "assessment": {
            "value": "inconclusive",
            "codes": ["not_computed"],
            "reason": "computed once: the second computation did not run",
        },
        "headline": {"text": "The estimate is 2.0 with interval [1.0, 3.0]."},
        "next_step": "replicate",
    }
    result = {"experiment_id": "H1-main", "n_used": 100, "estimate": {"value": 2.0}}
    return {
        PLAN: {"hypotheses": [hypothesis]},
        BUNDLE: {"verdicts": [verdict], "confirmatory_results": [result]},
    }


def test_the_report_of_a_withheld_claim_opens_its_answer_with_the_withheld_state() -> None:
    objects = withheld_objects()
    found = manifest(objects, [])

    answer = report_md(objects, found).split("## 2.")[0]

    assert answer.index("Claim withheld") < answer.index("The estimate is 2.0")
    assert found["summary"][0]["second_computation"] == "not run"
