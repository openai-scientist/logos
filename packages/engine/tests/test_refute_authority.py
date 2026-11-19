"""A computed misfit never changes what the researcher settled: it is put beside the record,
which stays in force with its status and value. An agent's own role is contested by the same
misfit (the positive control)."""

import pytest
from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    Refutation,
    in_force,
    role_subject,
)

from logos_engine import refute
from logos_engine.decisions import record

SUBJECT = role_subject("sessions", "mobility", "severity")
MISFIT = Refutation(
    id="hypothesis:unrelated:severity",
    implication="chosen_unrelated",
    column="severity",
    fits=False,
    level=0.05,
    words="severity is unrelated to every anchor given the exposure",
    stage="hypothesis",
)


def _settled(by):
    held, _ = record(
        [],
        kind=COVARIATE_ROLE,
        subject=SUBJECT,
        value="common_cause",
        by=by,
        stage="hypothesis",
        reason="severity is judged at intake and shapes both",
    )
    held, _ = record(
        held,
        kind=COLUMN_TIME,
        subject="severity",
        value="before",
        by=by,
        stage="hypothesis",
        reason="judged at intake",
    )
    before = {
        k: in_force(held, k, s) for k, s in ((COVARIATE_ROLE, SUBJECT), (COLUMN_TIME, "severity"))
    }
    after = refute.settle(held, [MISFIT], "sessions", "mobility", "hypothesis")
    return before, {
        k: in_force(after, k, s) for k, s in ((COVARIATE_ROLE, SUBJECT), (COLUMN_TIME, "severity"))
    }


@pytest.mark.parametrize("kind", [COVARIATE_ROLE, COLUMN_TIME])
def test_a_misfit_leaves_the_researchers_record_in_force_unchanged(kind):
    before, after = _settled("researcher")
    assert (after[kind].id, after[kind].by, after[kind].status, after[kind].value) == (
        before[kind].id,
        "researcher",
        before[kind].status,
        before[kind].value,
    )
    assert [f.id for f in after[kind].refutations] == [MISFIT.id]


def test_the_same_misfit_contests_an_agents_role():
    before, after = _settled("agent")
    assert after[COVARIATE_ROLE].id != before[COVARIATE_ROLE].id
    assert after[COVARIATE_ROLE].value == "contested"
