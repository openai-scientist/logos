"""The candidate pool and the readiness rows as stored data: a scan candidate is listed with its
rank and direction and no size, a disposition links to a hypothesis that carries its trace, the
row of an origin is green only with a traceable hypothesis, and the review task refuses the
hypotheses."""

import json

import pytest
from logos_contract.actions import ActionType
from logos_contract.handoff import CandidateDisposition
from logos_engine.harness import Actor
from logos_engine.harness.contract import current_unit
from logos_engine.harness.loop import bound_workspace

from logos_hypothesis import candidates, gaps, question_pin
from logos_hypothesis.hypotheses import EXPLORATION_SCANS, PROPOSE, SELECT_SET, record_hypothesis
from tests.unit.test_admissibility import proposal
from tests.unit.test_data_hypotheses import _test, candidate_args, scanned
from tests.unit.test_student_claim import workspace


def _dispose(ws, **fields):
    args = candidates.DispositionsArgs(dispositions=[candidates.Disposition(**fields)])
    with bound_workspace(ws):
        return candidates._record(None, args)


def test_a_scan_candidate_is_listed_without_a_size_and_its_data_row_turns_green_when_proposed():
    ws = scanned(_test("OrgSize", "JobSat", 1, 0.01), _test("Age", "JobSat", 2, 0.02))
    pool = candidates.build_pool(ws)
    ids = [c["id"] for c in pool if c["kind"] == "data"]
    assert ids == ["data:scan-1:1", "data:scan-1:2"]
    for number in ("0.4321", "0.0123", "0.2468"):
        assert number not in json.dumps(pool)
    red = next(r for r in candidates.readiness(ws) if r["kind"] == "data")
    assert red["state"] == "red" and red["candidates"] == 2 and red["with_disposition"] == 0
    made = record_hypothesis(ws, candidate_args(ws.get(EXPLORATION_SCANS)[0]["tests"][0]))
    assert "id" in made, made
    row = next(r for r in candidates.readiness(ws) if r["kind"] == "data")
    assert row["state"] == "green" and row["hypotheses"] == [made["id"]]
    # a hypothesis left out of the set lends its origin no green row
    held = next(r for r in candidates.readiness(ws, ["H0"]) if r["kind"] == "data")
    assert held["state"] == "red" and held["hypotheses"] == []
    kept = next(r for r in candidates.readiness(ws, [made["id"]]) if r["kind"] == "data")
    assert kept["state"] == "green"
    # the limits of the hand-off read the same selection: leaving the hypothesis out adds one
    left_out = candidates.readiness_gaps(ws, ["H0"])
    assert len(left_out) == len(candidates.readiness_gaps(ws, [made["id"]])) + 1
    # the other candidate is left with a reason; a disposition that names no hypothesis is refused
    refused = _dispose(ws, candidate_id=ids[1], action="propose", hypothesis_id="H9", reason="x")
    assert refused["errors"] and refused["recorded"] == 0
    blank = _dispose(ws, candidate_id=ids[1], action="leave", reason=" ")
    assert blank["errors"] and blank["recorded"] == 0
    done = _dispose(ws, candidate_id=ids[1], action="leave", reason="age is a column of the claim")
    assert done["recorded"] == 1
    stored = CandidateDisposition.model_validate(ws.get(candidates.DISPOSITIONS)[0])
    assert stored.candidate_id == ids[1] and stored.action == "leave"
    assert not [i for i in done["candidates_without_disposition"] if i.startswith("data:")]


def test_a_data_row_with_every_candidate_left_is_red_with_the_reason_and_asks_for_no_more():
    ws = scanned(_test("OrgSize", "JobSat", 1, 0.01))
    _dispose(ws, candidate_id="data:scan-1:1", action="need_data", reason="x", needs="a pre-period")
    row = next(r for r in candidates.readiness(ws) if r["kind"] == "data")
    assert row["state"] == "red" and "need_data" in row["reason"]
    assert candidates.check_kind(candidates.DATA)(ws).not_applicable


@pytest.mark.parametrize(
    ("unit", "refused"),
    [
        ("repair-hypothesis_set-1", False),
        ("question:set", False),
        ("by_code:selected_set", False),
        (None, False),
        ("repair-evidence_review-1", True),
        ("repair-protocol-2", True),
        ("empty-hypotheses", True),
    ],
)
def test_the_set_is_selected_only_in_the_claims_task_a_question_or_code(unit, refused):
    guard = candidates.selection_only("hypothesis_set")
    token = current_unit.set(unit)
    try:
        said = guard(ActionType(name=SELECT_SET, group=PROPOSE.group), {})
        proposed = guard(ActionType(name=PROPOSE.name, group=PROPOSE.group), {})
    finally:
        current_unit.reset(token)
    assert bool(said) is refused
    assert proposed is None  # a hypothesis is proposed or revised in any task, the review's too


def test_a_chosen_gap_with_no_card_is_proposed_from_the_pool_and_the_pinned_question():
    """The pool lists the gap with the bases it can use and the quote of the other cell's card, so
    a proposal on the gap needs no read of ``cards``; with no map, the question it names is the
    pinned one, and without the pin the same proposal is refused."""
    ws = workspace()
    gap = {"exposure": "remote", "outcome": "satisfaction"}
    columns = {"exposure_column": "RemoteWork", "outcome_column": "JobSat"}
    ws.put(gaps.CANDIDATES, {"ranked": [{"id": "G1", **gap, **columns}]}, Actor.code)
    ws.put(gaps.SELECTED, {"ids": ["G1"], "cells": [{**gap, **columns}]}, Actor.code)
    cell = next(c for c in candidates.build_pool(ws) if c["id"] == "literature:remotexsatisfaction")
    assert cell["cards"] == [] and set(cell["bases"]) == {"theory"}  # positive control: no pin yet
    ws.put(question_pin.OBJECT, {"text": "q", "refs": ["gap:G1"]}, Actor.agent)
    pool = candidates.build_pool(ws)
    cell = next(c for c in pool if c["id"] == "literature:remotexsatisfaction")
    assert set(cell["bases"]) == {"question", "theory"} and cell["chosen_gap"] == [columns]
    other = next(c for c in pool if c["id"] == "literature:sizexsatisfaction")
    assert other["cards"][0]["effects"][0]["quote"] == "r"
    made = record_hypothesis(
        ws,
        proposal(
            exposure="remote",
            exposure_column="RemoteWork",
            outcome="satisfaction",
            column="JobSat",
        ),
    )
    assert "id" in made, made
    ws.put(question_pin.OBJECT, None, Actor.agent)
    refused = record_hypothesis(
        ws,
        proposal(
            exposure="remote",
            exposure_column="RemoteWork",
            outcome="satisfaction",
            column="JobSat",
        ),
    )
    assert "basis question needs" in json.dumps(refused)
