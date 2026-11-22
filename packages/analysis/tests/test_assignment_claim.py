"""The claim kind and the open rivals read one record: how the exposure was assigned."""

import pytest
from logos_contract.handoff_decisions import ASSIGNMENT, ROWS_KEPT, Decision

from logos_analysis.assignment import unclosed
from logos_analysis.finding import claim_kind_of, decided_by_of

UNMEASURED = {"kind": "confounder", "columns": [], "statement": "a cause no column measures"}
NOT_ADJUSTED = {"kind": "confounder", "columns": ["age"], "statement": "age drives both"}
MEDIATOR = {"kind": "mediator", "columns": ["age"], "statement": "age lies on the way"}
SELECTION = {"kind": "selection", "columns": ["flag"], "statement": "rows were cut on flag"}
PASSAGE = ["passage:codebook:codebook.pdf"]


def record(status: str, by: str = "agent", refs: list[str] | None = None) -> Decision:
    return Decision(
        id=f"{ASSIGNMENT}:H1#1",
        kind=ASSIGNMENT,
        subject="H1",
        value="random",
        by=by,  # type: ignore[arg-type]
        reason="Sleep coaching was assigned by a lottery.",
        evidence_refs=PASSAGE if refs is None else refs,
        status=status,  # type: ignore[arg-type]
        stage="hypothesis",
        at="2026-01-01",
    )


def rows_kept(*columns: str) -> Decision:
    """The rows record in force: a filter on each of ``columns`` (none: every row is kept)."""
    value = {"filters": [{"variable": c, "levels": ["1"]} for c in columns], "population": []}
    return record("standing", refs=[]).model_copy(
        update={"id": f"{ROWS_KEPT}:H1#1", "kind": ROWS_KEPT, "value": value, "by": "code"}
    )


@pytest.mark.parametrize(
    ("rival", "records", "kind", "open_rivals"),
    [
        (
            UNMEASURED,
            [record("standing")],
            "effect",
            0,
        ),  # a passage code found: the cause no column measures closes
        (UNMEASURED, [record("confirmed", by="researcher", refs=[])], "effect", 0),  # their word
        # the positive control: the same hypothesis and rival with no assignment record
        (UNMEASURED, [], "associates", 1),
        (UNMEASURED, [record("proposed")], "associates", 1),  # no passage code found
        (UNMEASURED, [record("standing", refs=[])], "associates", 1),  # no passage cited
        # a step on the way is part of the total effect: it never lowers the kind
        (MEDIATOR, [record("standing")], "effect", 0),
        # a confounder column that is not adjusted stays open
        (NOT_ADJUSTED, [rows_kept()], "associates", 1),
        # selection lowers the kind only when the rows were cut on a column of the rival
        (SELECTION, [], "associates", 1),  # no rows record: what was cut is unknown
        (SELECTION, [rows_kept()], "effect", 0),
        (SELECTION, [rows_kept("other")], "effect", 0),
        (SELECTION, [rows_kept("flag")], "associates", 1),
    ],
)
def test_a_rival_lowers_the_claim_kind_only_when_the_records_leave_it_open(
    rival, records, kind, open_rivals
):
    hypothesis = {"id": "H1", "claim_type": "causal", "rivals": [rival]}
    assert claim_kind_of(records, hypothesis, [], [], False)[0] == kind
    assert len(unclosed(records, "H1", [rival])) == open_rivals


@pytest.mark.parametrize(
    ("rival", "records", "starts", "lacks"),
    [
        # a random assignment on a passage decides the kind: it is named with the passage
        (UNMEASURED, [record("standing")], ["assignment at random", "closed confounder"], "open"),
        # the positive control: no assignment, so the open rival is named by its kind
        (UNMEASURED, [], ["open confounder"], "assignment at random"),
        (NOT_ADJUSTED, [rows_kept()], ["open confounder on age"], "closed"),
        (SELECTION, [rows_kept("flag")], ["open selection on flag"], "closed"),
        (SELECTION, [rows_kept("other")], ["closed selection on flag"], "open"),
    ],
)
def test_the_finding_names_what_decided_its_claim_kind(rival, records, starts, lacks):
    hypothesis = {"id": "H1", "claim_type": "causal", "rivals": [rival]}
    found = decided_by_of(records, hypothesis, [], [], False)
    assert found
    for start in starts:
        assert any(item.startswith(start) for item in found)
    assert not any(item.startswith(lacks) for item in found)
    if records and records[0].kind == ASSIGNMENT:
        assert any(PASSAGE[0] in item for item in found)
