import pytest
from pydantic import ValidationError

from logos_contract import (
    Finding,
    ReviewFindings,
)


def finding(**kwargs):
    return Finding.model_validate(
        dict(
            finding_id="F1-1",
            anchor={"locator": "item:H2"},
            severity="major",
            issue="Missing baseline",
            author="reviewer",
        )
        | kwargs
    )


@pytest.mark.parametrize("blocking,passed", [(True, True), (False, False)])
def test_passed_must_match_blocking_findings(blocking, passed):
    with pytest.raises(ValidationError):
        ReviewFindings(
            round=1,
            reviewed_artifact_id="a",
            reviewer_model="review",
            findings=[finding(severity="blocking" if blocking else "major")],
            passed=passed,
        )
