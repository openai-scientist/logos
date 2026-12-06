"""choose_design and read_threat: the study's design among the Writing Bank's designs, and each of
its threats to validity read against the plan, with the fork that checks it. A threat that
applies, or may, with no fork is a gap the lock states; a question of prediction no hypothesis
claims is one too. Neither ever blocks the lock."""

from types import SimpleNamespace

import pytest

from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.bank_design import (
    BANK_DESIGN,
    STUDY_QUESTION,
    bank_design_of,
    question_gaps,
    threat_gaps,
)
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call

FRAME = SimpleNamespace(
    bank_release="2026.11.12",
    collections={
        "designs": [
            {
                "id": "rd.records",
                "name": "Records study",
                "assignment": "none",
                "threats": ["vt.order", "vt.confounding"],
                "status": "draft",
            },
            {"id": "rd.trial", "name": "Trial", "threats": []},
        ],
        "threats": [
            {
                "id": "vt.order",
                "name": "Order",
                "mechanism": "m",
                "mitigation": "landmark",
                "status": "draft",
            },
            {
                "id": "vt.confounding",
                "name": "Confounding",
                "mechanism": "c",
                "mitigation": "adjust",
                "status": "approved",
            },
            {"id": "vt.other", "name": "Unrelated"},
        ],
    },
)


@pytest.fixture
def placed():
    ctx, ws = world.filled("timing")
    put(ws, BANK_DESIGN, bank_design_of(FRAME))
    return ctx, ws


def test_the_bank_design_keeps_the_designs_and_only_the_threats_they_name():
    found = bank_design_of(FRAME)
    assert [d["id"] for d in found["designs"]] == ["rd.records", "rd.trial"]
    assert {t["id"] for t in found["threats"]} == {"vt.order", "vt.confounding"}
    assert bank_design_of(None) is None


def test_a_design_must_be_one_of_the_banks(placed):
    ctx, ws = placed
    assert "is not one of the bank's designs" in str(
        call(ctx, ws, "choose_design", design="rd.unknown", reason="the rows are records")
    )
    assert threat_gaps(ws) == [
        "the study's design is not chosen among the bank's designs (choose_design)"
    ]


def test_each_threat_of_the_design_is_read_and_one_that_applies_needs_a_fork(placed):
    ctx, ws = placed
    call(ctx, ws, "choose_design", design="rd.records", reason="the rows are student records")
    gaps = threat_gaps(ws)
    assert len(gaps) == 2 and all("is not read against the plan" in g for g in gaps)
    call(ctx, ws, "read_threat", threat="vt.order", applies="yes", ground="units recorded late")
    call(ctx, ws, "read_threat", threat="vt.confounding", applies="no", ground="adjusted for all")
    [gap] = threat_gaps(ws)
    assert "'Order' applies" in gap and "landmark" in gap
    refused = call(
        ctx,
        ws,
        "read_threat",
        threat="vt.order",
        applies="yes",
        ground="units recorded late",
        fork="no_such_fork",
    )
    assert "the plan holds no fork no_such_fork" in str(refused)


def test_the_plan_carries_the_design_the_readings_and_the_gaps(placed):
    ctx, ws = placed
    call(ctx, ws, "choose_design", design="rd.records", reason="the rows are student records")
    call(ctx, ws, "read_threat", threat="vt.order", applies="unclear", ground="not stated")
    plan = assemble(ws)
    assert plan.design == {
        "design": "rd.records",
        "reason": "the rows are student records",
        "release": "2026.11.12",
    }
    assert plan.threat_readings["vt.order"]["applies"] == "unclear"
    kinds = [g["kind"] for g in plan.open_gaps]
    assert "design_threat" in kinds


def test_a_question_of_prediction_no_hypothesis_claims_is_a_gap(placed):
    _, ws = placed
    put(ws, STUDY_QUESTION, {"text": "How well can dropout be predicted?"})
    assert (
        question_gaps(ws)
        and "no hypothesis of the plan claims a prediction" in question_gaps(ws)[0]
    )
    put(ws, STUDY_QUESTION, {"text": "Is remote work associated with satisfaction?"})
    assert question_gaps(ws) == []


def test_a_threat_the_plans_fork_checks_leaves_no_gap(placed):
    from logos_experiment_design.tools.bank_design import plan_fork_names

    ctx, ws = placed
    call(ctx, ws, "choose_design", design="rd.records", reason="the rows are student records")
    fork = sorted(plan_fork_names(ws))[0]
    call(ctx, ws, "read_threat", threat="vt.order", applies="yes", ground="units late", fork=fork)
    call(
        ctx,
        ws,
        "read_threat",
        threat="vt.confounding",
        applies="yes",
        ground="no one assigned the exposure",
        fork=fork,
    )
    assert threat_gaps(ws) == []
    assert assemble(ws).threat_readings["vt.order"]["fork"] == fork


def test_the_plan_the_lock_shows_states_the_design_and_each_reading(placed):
    from logos_experiment_design.report.render import render_sap

    ctx, ws = placed
    call(ctx, ws, "choose_design", design="rd.records", reason="the rows are student records")
    call(ctx, ws, "read_threat", threat="vt.order", applies="unclear", ground="not stated")
    call(
        ctx,
        ws,
        "read_threat",
        threat="vt.confounding",
        applies="no",
        ground="every column was recorded before the exposure",
    )
    sap = render_sap(assemble(ws))
    assert "## Design and its threats to validity" in sap
    assert "rd.records" in sap and "the rows are student records" in sap
    assert "| vt.order | may apply | not stated | no fork |" in sap
    assert "| vt.confounding | does not apply |" in sap


def test_a_plan_with_no_bank_design_shows_no_design_section(placed):
    from logos_experiment_design.report.render import render_sap

    _, ws = placed
    assert "Design and its threats" not in render_sap(assemble(ws))
