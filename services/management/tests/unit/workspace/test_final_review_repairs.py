import pytest

from management.core.errors import APIError
from management.workspace.final_review import require_repairs


def test_a_run_whose_work_did_not_change_after_its_review_needs_no_repairs():
    require_repairs(False, None, False)


@pytest.mark.parametrize(
    ("restatement", "verified", "missing", "present"),
    [
        (None, False, ["rechecked as fixed", "restatement"], []),
        ("  ", True, ["restatement"], ["rechecked as fixed"]),
        ("Fixed the stop.", False, ["rechecked as fixed"], ["the restatement"]),
    ],
)
def test_a_changed_work_is_refused_naming_what_is_missing_and_whose_part_it_is(
    restatement, verified, missing, present
):
    with pytest.raises(APIError) as refused:
        require_repairs(True, restatement, verified)
    said = refused.value.message.split("missing:")[1].split(".")[0]
    assert refused.value.code == "REPAIRS_REQUIRED"
    assert all(word in said for word in missing) and not any(word in said for word in present)
    assert "record_finding_recheck" in refused.value.message
    assert "the person then completes the Run" in refused.value.message


def test_a_changed_work_with_a_verified_repair_and_a_restatement_completes():
    require_repairs(True, "Fixed the stop.", True)
