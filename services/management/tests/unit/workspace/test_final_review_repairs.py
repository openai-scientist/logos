import pytest

from management.core.errors import APIError
from management.workspace.final_review import require_clear, require_repairs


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


def _finding(index, rechecked, clear_when="the question serves the goal"):
    return {"index": index, "text": f"finding {index} text", "clear_when": clear_when,
            "rechecked": rechecked}  # fmt: skip


@pytest.mark.parametrize(
    ("rechecked", "code", "way_on"),
    [
        (False, "REVIEW_RECHECK_REQUIRED", "record_finding_recheck"),
        (True, "REVIEW_BLOCKED", "ask_researcher"),
    ],
)
def test_an_open_finding_refuses_completion_naming_it_what_clears_it_and_the_way_on(
    rechecked, code, way_on
):
    with pytest.raises(APIError) as refused:
        require_clear([_finding(7, rechecked), _finding(11, rechecked, "")])
    said = refused.value.message
    assert refused.value.code == code and way_on in said
    assert "#7 finding 7 text (clears when: the question serves the goal)" in said
    assert "#11 finding 11 text" in said and "#11 finding 11 text (" not in said


def test_no_open_finding_lets_the_run_complete():
    require_clear([])
