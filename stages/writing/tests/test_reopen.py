"""A decision the assistant took in a light run, the researcher opens again at a later gate: the
way they choose, with their reason, is kept, the run goes back to the step that takes it, and that
step takes their way. A way not offered, a decision not taken, or no reason is refused and kept."""

from __future__ import annotations

from pathlib import Path

from logos_contract import InteractionMode

from logos_writing import reopen
from logos_writing.feedback import Feedback
from logos_writing.steps.common import research_decision

from .test_research_decisions import OPTIONS, Ctx


class RunCtx(Ctx):
    run_id = "run-1"


def _taken(ctx) -> list[dict]:
    return [
        research_decision(ctx, "D-stance", "Stance?", OPTIONS, "a", "as planned"),
        research_decision(ctx, "D-scope", "Scope?", OPTIONS, "a", "write"),
    ]


def test_a_reopened_decision_is_taken_the_researchers_way_by_its_own_step(tmp_path: Path):
    feedback = Feedback(tmp_path)
    reopen.FEEDBACK = feedback
    ctx = RunCtx(InteractionMode.light)
    try:
        taken = _taken(ctx)
        given = [
            {"decision": "D-stance", "answer": "b", "why": "the prior study used another cohort"},
            {"decision": "D-scope", "answer": "z", "why": "x"},
            {"decision": "D-nothing", "answer": "a", "why": "x"},
            {"decision": "D-scope", "answer": "b", "why": " "},
        ]
        standing = reopen.record(ctx, feedback, given, taken, "researcher")
        assert [e["decision"] for e in standing] == ["D-stance"]
        kept = feedback.load(ctx, reopen.FILE)
        assert [e.get("refused") for e in kept[1:]] == [
            "D-scope offers a, b",
            "the run took no decision D-nothing",
            "say why the decision is taken another way",
        ]
        order = ["data_report", "evaluate", "contracts", "draft_conclusion"]
        assert reopen.earliest(standing, order) == "contracts"
        # the step that takes the decision now takes the researcher's way, without asking
        again = research_decision(ctx, "D-stance", "Stance?", OPTIONS, "a", "as planned")
        assert again["answer"] == "b" and again["by"] == "researcher"
        assert again["why"] == "the prior study used another cohort" and again["reopened"]
        assert ctx.asked == []
        # a decision not reopened is taken as before
        assert research_decision(ctx, "D-scope", "Scope?", OPTIONS, "a", "write")["answer"] == "a"
    finally:
        reopen.FEEDBACK = None


def test_a_gate_answer_names_the_decisions_it_opens_again():
    assert reopen.asked({"reopen": [{"decision": "D-scope"}, "junk"]}) == [{"decision": "D-scope"}]
    assert reopen.asked({}) == [] and reopen.asked({"reopen": "D-scope"}) == []
    assert reopen.earliest([], ["a"]) is None


def test_the_gates_show_each_decision_taken_with_its_ways():
    from logos_writing.gate_words import REOPEN_HEAD, reopen_lines

    taken = _taken(Ctx(InteractionMode.light))
    text = reopen_lines(taken)
    assert REOPEN_HEAD in text
    assert "- D-stance: Stance? Taken by the assistant: A way. Ways: a, b" in text
    assert reopen_lines([]) == ""


def test_a_check_asked_for_a_threat_is_the_statements_steps_decision():
    assert reopen.owner("D-check-vt.confounding") == "axis"
    assert reopen.owner("D-scope") == "data_report" and reopen.owner("D-x") is None


def test_an_unchecked_threat_is_the_papers_next_step_unless_the_researcher_asks_for_its_check():
    from logos_writing.steps.axis import check_amendments, check_requests

    table = [
        {
            "threat": "vt.confounding",
            "name": "Confounding",
            "applies": "yes",
            "coverage": "partial",
            "ground": "observational records",
            "mitigation": "a sensitivity analysis of unmeasured confounding",
            "refs": ["H1-main"],
        },
        {"threat": "vt.x", "name": "X", "applies": "no", "coverage": "none", "mitigation": "m"},
    ]
    light = Ctx(InteractionMode.light)
    (taken,) = check_requests(light, table)
    assert taken["stop"] == "D-check-vt.confounding" and taken["answer"] == "future_work"
    assert light.asked == [] and check_amendments([taken], table) == []
    guided = Ctx(InteractionMode.light, stage_reviews=True, answer="request")
    (asked,) = check_requests(guided, table)
    (request,) = check_amendments([asked], table)
    assert request["outcome_accessed"] and request["analysis_class"] == "exploratory"
    assert request["check"].startswith("a sensitivity analysis") and not request["raises_claim"]


def test_a_step_outside_a_run_takes_no_reopened_way(tmp_path: Path):
    reopen.FEEDBACK = Feedback(tmp_path)
    try:
        assert reopen.chosen(Ctx(InteractionMode.light), "D-scope") is None
    finally:
        reopen.FEEDBACK = None


def test_a_threat_at_the_root_of_the_design_may_send_the_study_back():
    import json

    import pytest
    from logos_contract.artifacts import ExperimentResultPackage
    from logos_engine import StepError

    from logos_writing.steps.axis import check_requests

    from .support.data import erp_bytes

    pkg = ExperimentResultPackage.model_validate(json.loads(erp_bytes()))
    primary = next(
        h.hypothesis_id for h in pkg.protocol.specification.hypotheses if h.priority == "primary"
    )
    threat = {
        "threat": "vt.ambiguous-temporal-precedence",
        "name": "Ambiguous temporal precedence",
        "status": "approved",
        "applies": "yes",
        "coverage": "none",
        "ground": "the exposure is counted while the outcome can occur",
        "mitigation": "a landmark analysis",
        "bears_on": [primary],
    }
    light = Ctx(InteractionMode.light, answer="send_back")
    with pytest.raises(StepError) as raised:
        check_requests(light, [threat], pkg)
    assert raised.value.code == "SEND_BACK_TO_DESIGN" and light.asked
    # a draft entry, or one a check tests in part, is not the root of the design: no send-back
    (taken,) = check_requests(Ctx(InteractionMode.light), [{**threat, "status": "draft"}], pkg)
    assert "send_back" not in [o["id"] for o in taken["options"]]
