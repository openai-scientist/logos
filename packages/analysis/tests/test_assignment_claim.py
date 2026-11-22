"""The claim kind and the open rivals read one record: how the exposure was assigned."""

import pytest
from logos_contract.handoff_decisions import ASSIGNMENT, Decision

from logos_analysis.assignment import unclosed
from logos_analysis.finding import claim_kind_of

UNMEASURED = {"kind": "confounder", "columns": [], "statement": "a cause no column measures"}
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


@pytest.mark.parametrize(
    ("records", "kind", "open_rivals"),
    [
        (
            [record("standing")],
            "effect",
            0,
        ),  # a passage code found: the cause no column measures closes
        ([record("confirmed", by="researcher", refs=[])], "effect", 0),  # the researcher's word
        # the positive control: the same hypothesis and rival with no assignment record
        ([], "associates", 1),
        ([record("proposed")], "associates", 1),  # no passage code found: it identifies nothing
        ([record("standing", refs=[])], "associates", 1),  # standing with no passage cited
    ],
)
def test_a_random_assignment_closes_the_rival_no_column_measures_and_only_then(
    records, kind, open_rivals
):
    hypothesis = {"id": "H1", "claim_type": "causal", "rivals": [UNMEASURED]}
    assert claim_kind_of(records, hypothesis, [], [], False)[0] == kind
    assert len(unclosed(records, "H1", [UNMEASURED])) == open_rivals
