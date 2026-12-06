"""A computed misfit never changes what the researcher settled: it is put beside the record,
which stays in force with its status and value. An agent's own role is contested by the same
misfit (the positive control). A record stands only while what it rests on stands."""

import pytest
from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    DIRECTION,
    MECHANISM,
    Refutation,
    in_force,
    role_subject,
)

from logos_engine import refute
from logos_engine.answering import OptionSets
from logos_engine.context import Answer
from logos_engine.decisions import record, usable


def _said(gate, kind, by="researcher"):
    """The answer at ``gate`` whose chosen option sets ``kind``, for a record by the researcher."""
    sets = [OptionSets(kind=kind)]
    given = Answer(
        option_id="pick", label="pick", text="", by="researcher", gate_id=gate, sets=sets
    )
    return {"answer": given} if by == "researcher" else {}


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
        **_said("g1", COVARIATE_ROLE, by),
    )
    held, _ = record(
        held,
        kind=COLUMN_TIME,
        subject="severity",
        value="before",
        by=by,
        stage="hypothesis",
        reason="judged at intake",
        **_said("g2", COLUMN_TIME, by),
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


@pytest.mark.parametrize(
    ("ground", "stands"),
    [
        ("standing", True),  # the positive control: it rests on a record that stands
        ("guess", False),  # a one-shot reading proposes only
        ("overruled", False),
    ],
)
def test_a_record_resting_on_a_proposed_or_overruled_record_does_not_stand(ground, stands):
    held, tier = record(
        [],
        kind=MECHANISM,
        subject="H1",
        value="severity is judged at intake",
        by="agent",
        stage="dataset",
        reason="the codebook says so",
        guess=ground == "guess",
    )
    if ground == "overruled":
        held, _ = record(
            held,
            kind=MECHANISM,
            subject="H1",
            value="later",
            by="researcher",
            stage="dataset",
            **_said("g3", MECHANISM),
        )
    held, built = record(
        held,
        kind=DIRECTION,
        subject="H1",
        value="> 0",
        by="agent",
        stage="hypothesis",
        reason="it rests on the mechanism",
        rests_on=[tier.id],
    )
    assert (built.status == "standing") is stands
    assert (usable(held, DIRECTION, "H1") is not None) is stands
