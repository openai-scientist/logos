"""Which hypotheses may be tested: a basis (a chosen gap, the question, a theory) checked by code,
a map position that is a label and never a reason to drop, and testability read from the
dictionary of the table."""

from typing import Any

import pytest
from pydantic import ValidationError

from logos_hypothesis.hypotheses import (
    ProposeArgs,
)


def _part(answer: str) -> dict[str, str]:
    return {"answer": answer, "sentence": "Age is fixed at birth."}


#: Age as a common cause, in the parts the agent states.
AGE_PARTS = {
    "exposure_changes_it": _part("no"),
    "outcome_changes_it": _part("no"),
    "it_changes_exposure": _part("yes"),
    "it_changes_outcome": _part("yes"),
    "fixed": _part("before"),
}


def proposal(
    outcome: str = "readmitted",
    column: str = "Readmitted",
    basis: str = "question",
    exposure: str = "intensity",
    exposure_column: str = "RehabIntensity",
    **over: Any,
) -> ProposeArgs:
    return ProposeArgs.model_validate(
        {
            "statement": "More intensive rehabilitation goes with a better result.",
            "claim_type": "association",
            "basis": basis,
            "exposure": exposure,
            "outcome": outcome,
            "card_ids": [],
            "variables": {"exposure": [exposure_column], "outcome": [column], "covariates": []},
            "draft_estimand": {
                "population": "patients",
                "exposure_contrast": "high versus low",
                "outcome": outcome,
                "summary_measure": "risk difference",
            },
            "prediction": "< 0",
            "confounders": [{"name": "age", "column": "Age", "parts": AGE_PARTS}],
            **over,
        }
    )


def test_a_tool_call_cannot_claim_a_basis_that_only_an_exploration_scan_may_write():
    assert proposal(basis="question").basis == "question"  # positive control: the call is valid
    with pytest.raises(ValidationError, match="basis"):
        proposal(basis="data")
