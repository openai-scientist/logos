"""An assignment the agent states is recorded as standing only when code finds its words in a
passage the dataset stage found about the exposure column."""

import pytest
from logos_analysis.assignment import assigned_at_random
from logos_contract.handoff_decisions import QUESTION_KIND
from logos_engine.harness import bound_workspace

from logos_hypothesis import ledger
from logos_hypothesis.hypotheses import check_hypotheses
from logos_hypothesis.student_claim import student_tools
from tests.unit.test_student_claim import SNAPSHOT, stated, workspace

REF = "passage:codebook:codebook.pdf"
TEXT = "assigned_coaching: Whether the lottery gave the participant a place in sleep coaching."
DENIED_REF = "passage:document:protocol.pdf"
DENIED = "Participants were not randomly assigned to sleep coaching; they chose it."


def snapshot(subject: str) -> dict:
    record = {
        "id": f"column_time:{subject}#1",
        "kind": "column_time",
        "subject": subject,
        "value": "concurrent",
        "by": "agent",
        "reason": TEXT,
        "evidence_refs": [REF],
        "status": "proposed",
        "stage": "dataset",
        "at": "2026-01-01",
    }
    denied = {**record, "id": f"column_meaning:{subject}#1", "kind": "column_meaning"}
    denied |= {"reason": DENIED, "evidence_refs": [DENIED_REF]}
    return {**SNAPSHOT, "decisions": [record, denied]}


HYPOTHESIS = {
    "id": "H1",
    "variables": {"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": []},
    "question_kind": "effect",
    "kind_reason": "the student asks whether coaching works",
}


def read_student(ws, reading: dict) -> dict:
    """The student's stated claim, which the set is not complete without a reading of, then the
    agent's reading of it through its tool."""
    stated(ws)
    assert not check_hypotheses(ws).ok
    tool = next(ht.tool for ht in student_tools() if ht.tool.name == "read_student_claim")
    with bound_workspace(ws):
        return tool.run(None, tool.args.model_validate(reading))  # type: ignore[arg-type]


@pytest.mark.parametrize("path", ["agent", "student"])
@pytest.mark.parametrize(
    ("column", "quote", "refs", "established"),
    [
        # the positive control: the words are in the cited passage of the exposure column
        ("RemoteWork", "Whether the lottery gave the participant a place", [REF], True),
        ("RemoteWork", "Coaching was assigned by a coin flip at the first session", [REF], False),
        ("RemoteWork", "Whether the lottery gave the participant a place", ["passage:x:y"], False),
        # a passage about a column that is not the exposure
        ("JobSat", "Whether the lottery gave the participant a place", [REF], False),
        ("RemoteWork", "lottery", [REF], False),  # too short to stand for a passage
        ("RemoteWork", "", [], False),
        # a quote cut out of a denial: the passage says the opposite of what the quote says
        ("RemoteWork", "randomly assigned to sleep coaching", [DENIED_REF], False),
        ("RemoteWork", "not randomly assigned to sleep coaching", [DENIED_REF], False),
    ],
)
def test_a_passage_that_is_not_there_does_not_establish_the_assignment(
    path, column, quote, refs, established
):
    ws = workspace(snapshot(column))
    if path == "agent":
        ledger.record_kind(
            ws, {**HYPOTHESIS, "assignment_quote": quote, "assignment_refs": refs}, "agent"
        )
    else:
        reading = {"question_kind": "effect", "assignment_quote": quote, "assignment_refs": refs}
        refused = read_student(ws, reading)
        # a ref the stage does not hold is refused with no record at all
        assert ("error" in refused) is (refs == ["passage:x:y"])
        assert (ledger.in_force(ledger.held(ws), QUESTION_KIND, "H1") is not None) is (
            "error" not in refused
        )
    assert (assigned_at_random(ledger.held(ws), "H1") is not None) is established
