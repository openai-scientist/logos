import json

import pytest
from logos_agent import CellDisclosure
from logos_agent.ports import Withheld

from management.core.errors import APIError
from management.workspace.final_review import _as_text, require_clear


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


def test_a_review_passes_the_disclosure_as_one_text_and_rows_stay_withheld():
    """Bench run 1221-104500-1072: the review of a finding was withheld as if it held rows, so the
    assistant could not read it, nor see it closed. A row beside it is still withheld."""
    review = {"review_id": "critique-1", "version": 1, "state": "done",
              "findings": [{"index": 0, "text": "The sealed rows hold no outcome.",
                            "critic_evidence": ["finding-1"], "status": "open"}]}  # fmt: skip
    check = CellDisclosure().check
    with pytest.raises(Withheld):  # what the assistant met in that run
        check(review)
    shown = _as_text("review", review)
    passed = check(shown.data, allowed=frozenset(shown.words))
    assert json.loads(passed["review"]) == review
    rows = {"rows": [{"DateTime": "1/1/2017 0:00", "Temperature": 6.559}]}
    with pytest.raises(Withheld):
        check({**shown.data, **rows}, allowed=frozenset(shown.words))
