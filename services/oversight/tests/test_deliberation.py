import json
import tempfile
from pathlib import Path

import pytest
from logos_contract.handoff import EvidenceBundle, NextStepKind

from logos_oversight.deliberation import DeliberationError, briefing, deliberate
from logos_oversight.request_rules import refuse_gate_kinds
from logos_oversight.tools import Session
from logos_oversight.workspace import Workspace
from tests.helpers import (
    CASE,
    FINDINGS_BLOCKED,
    HYPOTHESES,
    KEY,
    FakePlatform,
    FakeWeb,
    ScriptedLLM,
    blob,
    call,
    decision,
    job_meter,
    ref,
    request,
    say,
)

AMENDMENTS = [
    {
        "version": 2,
        "fields": ["constraints"],
        "reason": "The GPU budget doubled.",
        "at": "2026-10-22T09:00:00Z",
    },
    {
        "version": 3,
        "fields": ["context"],
        "reason": "The deployment changed.",
        "at": "2026-10-22T10:00:00Z",
    },
]


async def _run(req, pi_replies, artifacts=None, web=None):
    with tempfile.TemporaryDirectory() as folder:
        platform, web = FakePlatform(artifacts or {}), web or FakeWeb()
        meter = job_meter(req.token_budget)
        session = Session(
            req=req,
            ws=Workspace(req.artifacts, KEY, transport=platform.transport),
            meter=meter,
            transport=web.transport,
            folder=Path(folder),
        )
        lead = ScriptedLLM(pi_replies, role="lead", meter=meter)
        result = await deliberate(req, session, lead=lead)
        return result, lead


def _hypothesis_request(**overrides):
    content = blob(HYPOTHESES)
    req = request(
        artifacts=[ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary")],
        **overrides,
    )
    return req, {"a1": content}


ACCEPT_13 = decision("accept", selection={"hypothesis_ids": ["H1", "H3"]})

ON_H1 = FINDINGS_BLOCKED | {
    "findings": [FINDINGS_BLOCKED["findings"][0] | {"anchor": {"locator": "item:H1/statement"}}]
}


def _blocked_request(findings=ON_H1, **overrides):
    content, review = blob(HYPOTHESES), blob(findings)
    req = request(
        artifacts=[
            ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary"),
            ref("r1", review, schema="review.findings/v1", role="review"),
        ],
        **overrides,
    )
    return req, {"a1": content, "r1": review}


def _directive(entry_id="12", text="Use only public data."):
    return {
        "entry_id": entry_id,
        "kind": "directive",
        "text": text,
        "actor": "user",
        "at": "2026-10-10T00:00:00Z",
    }


async def test_pi_investigates_verifies_and_decides():
    req, artifacts = _hypothesis_request()
    web = FakeWeb()
    pi = [
        call("list_artifacts"),
        call("read_artifact", artifact_id="a1"),
        call("read_artifact", artifact_id="a1", section="H2"),
        call("write_note", kind="risk", text="The reranker baseline is missing."),
        call("decide", **ACCEPT_13),
    ]
    result, lead = await _run(req, pi, artifacts, web)

    assert result.status == "decided"
    assert result.decision.selection == {"hypothesis_ids": ["H1", "H3"]}
    assert result.handoff == ["Prioritise H1"]
    assert set(result.usage) == {"lead"}
    seen = lead.observations()
    assert "3 hypotheses" in seen[1] and '"risk": "high"' in seen[2]
    assert "Retrieval of misleading" not in lead.calls[0][1]["content"]  # not pre-stuffed
    assert [(t.actor, t.tool) for t in result.trace if t.actor != "pi"] == []
    assert result.trace[2].summary == "read a1 section 'H2'"
    assert any(n.kind == "risk" and "reranker" in n.text for n in result.notebook)


async def test_only_the_charter_verifies_against_the_literature_and_the_hub():
    web = FakeWeb()
    external = [
        call("check_dataset", query="natural questions"),
        call("search_literature", query="misleading retrieval small models"),
    ]
    req, artifacts = _hypothesis_request()
    _, lead = await _run(req, [*external, call("decide", **ACCEPT_13)], artifacts, web)
    assert lead.observations()[:2] == [
        "error: unknown tool 'check_dataset'",
        "error: unknown tool 'search_literature'",
    ]
    assert web.queries == []

    req = request(kind="charter", charter=None, allowed=[{"action": "charter"}])
    charter = decision("charter", charter={"objectives": ["O"], "success_criteria": ["S"]})
    _, lead = await _run(req, [*external, call("decide", **charter)], web=web)
    seen = lead.observations()
    assert "natural_questions" in seen[0] and "license=cc-by-sa-3.0" in seen[0]
    assert "ACL" in seen[1]


async def test_guard_rejections_come_back_as_observations_the_agent_fixes():
    req, artifacts = _hypothesis_request()
    bad = decision("accept", selection={"hypothesis_ids": ["H1", "H9"]})
    good = decision("accept", selection={"hypothesis_ids": ["H1", "H3"]})
    result, lead = await _run(req, [call("decide", **bad), call("decide", **good)], artifacts)
    assert result.decision.selection["hypothesis_ids"] == ["H1", "H3"]
    assert "unknown ids ['H9']" in lead.observations()[0]


async def test_a_malformed_decision_is_an_observation_not_a_crash():
    req, artifacts = _hypothesis_request()
    pi = [call("decide", decision="not json at all"), call("decide", **ACCEPT_13)]
    result, lead = await _run(req, pi, artifacts)
    assert result.status == "decided"
    assert "`decision` must be an object" in lead.observations()[0]


async def test_text_without_a_tool_call_is_nudged_back_to_tools():
    req, artifacts = _hypothesis_request()
    result, lead = await _run(req, [say("Let me think."), call("decide", **ACCEPT_13)], artifacts)
    assert result.status == "decided"
    assert "Plain-text replies are discarded" in lead.calls[1][-1]["content"]


async def test_step_limit_fails_the_consultation():
    req, artifacts = _hypothesis_request()
    with pytest.raises(DeliberationError) as error:
        await _run(req, [call("list_artifacts")] * 24, artifacts)
    assert error.value.code == "step_limit"


async def test_unreadable_artifact_is_an_observation_not_a_crash():
    req = request(
        artifacts=[ref("a1", b"other", schema="hypothesis.hypotheses/v1", role="primary")]
    )
    pi = [
        call("read_artifact", artifact_id="a1"),
        call(
            "decide",
            **decision("stop", note="Inputs unreadable")
            | {"escalate": {"reason_code": "cannot_decide", "message": "Inputs unreadable."}},
        ),
    ]
    result, lead = await _run(req, pi, {"a1": blob(HYPOTHESES)})
    assert "sha256" in lead.observations()[0]
    assert result.decision.action == "stop"


async def test_accept_refuses_hypotheses_with_blocking_findings():
    req, artifacts = _blocked_request()
    without = decision("accept", selection={"hypothesis_ids": ["H2", "H3"]})
    result, lead = await _run(
        req, [call("decide", **ACCEPT_13), call("decide", **without)], artifacts
    )
    assert result.decision.selection == {"hypothesis_ids": ["H2", "H3"]}
    assert "['H1'] still have blocking review findings" in lead.observations()[0]


async def test_accept_takes_a_blocked_hypothesis_named_as_a_known_risk():
    req, artifacts = _blocked_request()
    risk = "Known risk H1 (F2 leakage): the plan must split by source before tuning."
    result, _ = await _run(req, [call("decide", **(ACCEPT_13 | {"handoff": [risk]}))], artifacts)
    assert result.decision.selection == {"hypothesis_ids": ["H1", "H3"]}
    assert result.handoff == [risk]


async def test_accept_is_refused_when_the_whole_artifact_is_blocked():
    req, artifacts = _blocked_request(FINDINGS_BLOCKED)
    stop = decision("stop", note="Whole artifact blocked.")
    result, lead = await _run(req, [call("decide", **ACCEPT_13), call("decide", **stop)], artifacts)
    assert "blocking finding on the whole artifact" in lead.observations()[0]
    assert result.decision.action == "stop"


NO_SEND_BACK = [{"action": "accept", "selection_key": "hypothesis_ids"}]


async def test_accept_over_a_whole_artifact_block_needs_a_handoff_when_no_send_back_is_allowed():
    req, artifacts = _blocked_request(FINDINGS_BLOCKED, allowed=NO_SEND_BACK)
    bare = ACCEPT_13 | {"handoff": []}
    risk = "Known risk F2 (leakage): the plan must split by source before tuning."
    named = ACCEPT_13 | {"handoff": [risk]}
    result, lead = await _run(req, [call("decide", **bare), call("decide", **named)], artifacts)
    assert "name each open blocking finding id in `handoff`" in lead.observations()[0]
    assert result.decision.action == "accept"
    assert result.handoff == [risk]


async def test_a_whole_artifact_block_is_checked_for_a_stage_without_a_selection_key():
    content, review = blob({"summary": "no items"}), blob(FINDINGS_BLOCKED)
    only_accept = [{"action": "accept"}]
    req = request(
        artifacts=[
            ref("a1", content, schema="other.doc/v1", role="primary"),
            ref("r1", review, schema="review.findings/v1", role="review"),
        ],
        allowed=only_accept,
    )
    risk = "Known risk F2 (leakage): the next stage must split by source before tuning."
    bare = decision("accept") | {"handoff": []}
    named = decision("accept") | {"handoff": [risk]}
    result, lead = await _run(
        req, [call("decide", **bare), call("decide", **named)], {"a1": content, "r1": review}
    )
    assert "name each open blocking finding id in `handoff`" in lead.observations()[0]
    assert result.handoff == [risk]


async def test_a_whole_artifact_finding_that_needs_evidence_does_not_refuse_accept():
    # Live: an unverified benchmark (needs_evidence) on the whole plan left the PI only escalate.
    evidence = FINDINGS_BLOCKED | {
        "findings": [FINDINGS_BLOCKED["findings"][0] | {"kind": "needs_evidence"}]
    }
    req, artifacts = _blocked_request(evidence)
    result, lead = await _run(req, [call("decide", **ACCEPT_13)], artifacts)
    assert lead.observations() == []
    assert result.decision.action == "accept"


# -- Actionable guard ---------------------------------------------------------------------


SUBSET = {"options_considered": [{"action": "accept", "summary": "All", "why_not": "Not enough"}]}
STOP = decision("stop", note="Cannot proceed.") | SUBSET
SEND_BACK = decision("send_back", target_stage_key="hypothesis", note="Name the baseline.") | SUBSET
NOT_FIXABLE = "cannot be fixed by revising this stage"


@pytest.mark.parametrize("action", [STOP, SEND_BACK])
async def test_leaving_the_stage_is_refused_when_no_open_problem_is_fixable(action):
    findings = ON_H1 | {"findings": [ON_H1["findings"][0] | {"kind": "needs_evidence"}]}
    req, artifacts = _blocked_request(findings)
    argued = action | {
        "options_considered": [{"action": "accept", "summary": "H2", "why_not": "Too thin"}]
    }
    final = decision("accept", selection={"hypothesis_ids": ["H2", "H3"]})
    result, lead = await _run(req, [call("decide", **argued), call("decide", **final)], artifacts)
    assert NOT_FIXABLE in lead.observations()[0]
    assert result.decision.action == "accept"


async def test_a_blocking_review_finding_of_kind_fix_makes_the_stage_fixable():
    findings = ON_H1 | {"findings": [ON_H1["findings"][0] | {"kind": "fix"}]}
    req, artifacts = _blocked_request(findings)
    argued = SEND_BACK | {
        "options_considered": [{"action": "accept", "summary": "H2", "why_not": "Too thin"}]
    }
    result, _ = await _run(req, [call("decide", **argued)], artifacts)
    assert result.decision.action == "send_back"


async def test_escalation_always_allows_leaving_the_stage():
    findings = ON_H1 | {"findings": [ON_H1["findings"][0] | {"kind": "needs_evidence"}]}
    req, artifacts = _blocked_request(findings)
    escalated = STOP | {
        "escalate": {"reason_code": "cannot_decide", "message": "A license is unverified."}
    }
    result, _ = await _run(req, [call("decide", **escalated)], artifacts)
    assert result.decision.action == "stop" and result.escalate is not None


# -- Subset guard ------------------------------------------------------------------------------


async def test_choosing_another_action_while_a_subset_is_sound_needs_an_accept_option():
    req, artifacts = _blocked_request()
    send_back = decision("send_back", target_stage_key="hypothesis", note="Redo it all")
    argued = send_back | {
        "options_considered": [
            {
                "action": "accept",
                "summary": "H2 and H3 only",
                "why_not": "H2 and H3 miss the question",
            }
        ]
    }
    result, lead = await _run(
        req, [call("decide", **send_back), call("decide", **argued)], artifacts
    )
    assert "must include an `accept` option (a subset) with `why_not`" in lead.observations()[0]
    assert result.decision.action == "send_back"
    assert "you may select without a known risk: H2, H3" in lead.calls[0][1]["content"]


async def test_no_subset_argument_is_needed_when_nothing_can_be_selected():
    req, artifacts = _blocked_request(FINDINGS_BLOCKED)
    stop = decision("stop", note="Whole artifact blocked.")
    result, lead = await _run(req, [call("decide", **stop)], artifacts)
    assert result.decision.action == "stop"
    assert "No item can be selected without a known risk" in lead.calls[0][1]["content"]


async def test_nothing_is_said_about_selection_when_the_stage_has_no_item_ids():
    content, review = blob({"summary": "no items"}), blob(FINDINGS_BLOCKED)
    req = request(
        artifacts=[
            ref("a1", content, schema="other.doc/v1", role="primary"),
            ref("r1", review, schema="review.findings/v1", role="review"),
        ]
    )
    stop = decision("stop", note="Stopping.")
    result, lead = await _run(req, [call("decide", **stop)], {"a1": content, "r1": review})
    assert result.decision.action == "stop"
    assert "can be selected" not in lead.calls[0][1]["content"]


# -- Directive guard ---------------------------------------------------------------------------


async def test_every_researcher_directive_must_be_cited():
    req, artifacts = _hypothesis_request(notebook=[_directive()])
    cited = ACCEPT_13 | {
        "directives_applied": [{"entry_id": "12", "how": "Both datasets are public."}]
    }
    result, lead = await _run(
        req, [call("decide", **ACCEPT_13), call("decide", **cited)], artifacts
    )
    assert "directives ['12'] are not in `directives_applied`" in lead.observations()[0]
    assert result.directives_applied[0].how == "Both datasets are public."
    assert "entry 12: Use only public data." in lead.calls[0][1]["content"]


async def test_escalation_waives_the_directive_citation():
    req, artifacts = _hypothesis_request(notebook=[_directive()])
    escalated = ACCEPT_13 | {
        "escalate": {"reason_code": "integrity", "message": "The directive asks to hide a result."}
    }
    result, _ = await _run(req, [call("decide", **escalated)], artifacts)
    assert result.escalate.reason_code == "integrity"


async def test_directives_also_bind_the_charter_and_a_pi_note_is_not_a_directive():
    note = _directive("13", "PI said so") | {"actor": "pi"}
    req = request(
        kind="charter",
        charter=None,
        allowed=[{"action": "charter"}],
        notebook=[_directive(), note],
    )
    charter = decision("charter", charter={"objectives": ["O"], "success_criteria": ["S"]})
    cited = charter | {"directives_applied": [{"entry_id": "12", "how": "Only public data."}]}
    result, lead = await _run(req, [call("decide", **charter), call("decide", **cited)])
    assert "directives ['12']" in lead.observations()[0]
    assert result.decision.charter.objectives == ["O"]


# -- Close guard -------------------------------------------------------------------------------


def _obligation(obligation_id, status):
    return {
        "obligation_id": obligation_id,
        "source_stage_key": "hypothesis",
        "item_id": "H1",
        "finding_id": "F2",
        "text": "Leakage",
        "target_stage_key": "experiment_design",
        "status": status,
    }


async def test_the_closing_report_names_every_open_or_unresolved_obligation():
    req = request(
        kind="close",
        allowed=[{"action": "report"}],
        obligations=[
            _obligation("R1", "unresolved"),
            _obligation("R2", "controlled"),
            _obligation("R3", "open"),
        ],
    )
    partial = decision("report", note="Limitations: R10 is unclear and R1 stays unresolved.")
    full = decision("report", note="Limitations: R1 is unresolved and R3 was never checked.")
    result, lead = await _run(req, [call("decide", **partial), call("decide", **full)])
    assert "missing ['R3']" in lead.observations()[0]
    assert "not as a range" in lead.observations()[0]
    assert (
        "R1 [unresolved] from hypothesis (H1, F2) for experiment_design"
        in lead.calls[0][1]["content"]
    )
    assert result.decision.note.startswith("Limitations: R1 is unresolved")


async def test_the_closing_report_lists_every_amendment_by_version():
    case = CASE | {"version": 3, "amendments": AMENDMENTS}
    req = request(kind="close", case=case, allowed=[{"action": "report"}])
    partial = decision("report", note="Version 2: the GPU budget doubled. Nothing else changed.")
    full = decision(
        "report", note="Version 2: the GPU budget doubled. Version 3: the deployment changed."
    )
    result, lead = await _run(req, [call("decide", **partial), call("decide", **full)])
    assert "missing versions [3]" in lead.observations()[0]
    assert "case:amendments[1]: version 3" in lead.calls[0][1]["content"]
    assert "Version 3" in result.decision.note


async def test_a_number_inside_a_longer_number_does_not_list_an_amendment():
    case = CASE | {"version": 2, "amendments": AMENDMENTS[:1]}
    req = request(kind="close", case=case, allowed=[{"action": "report"}])
    wrong = decision("report", note="We kept version 20 of the plan.")
    right = decision("report", note="v2: the GPU budget doubled.")
    result, lead = await _run(req, [call("decide", **wrong), call("decide", **right)])
    assert "missing versions [2]" in lead.observations()[0]
    assert result.decision.note == "v2: the GPU budget doubled."


async def test_a_closing_report_without_obligations_needs_no_limitations_list():
    req = request(kind="close", allowed=[{"action": "report"}])
    result, _ = await _run(req, [call("decide", **decision("report", note="Done."))])
    assert result.decision.action == "report"
    assert result.report.text == "Done."
    assert result.report.claims == []


async def test_a_stage_outcome_result_carries_no_report():
    req, artifacts = _hypothesis_request()
    result, _ = await _run(req, [call("decide", **ACCEPT_13)], artifacts)
    assert result.report is None


async def test_claims_that_are_not_a_list_are_sent_back():
    req = request(kind="close", allowed=[{"action": "report"}])
    bad = decision("report", note="Done.", claims="all of them")
    good = decision("report", note="Done.", claims="[]")
    result, lead = await _run(req, [call("decide", **bad), call("decide", **good)])
    assert "`claims` must be a list" in lead.observations()[0]
    assert result.report.claims == []


# -- kinds ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["gate_question", "gate_review"])
def test_gate_kinds_are_refused(kind):
    with pytest.raises(ValueError, match="unsupported_kind"):
        refuse_gate_kinds(request().model_copy(update={"kind": kind}))


async def test_charter_keeps_the_research_type_the_researcher_chose_and_the_domain_of_the_case():
    req = request(
        kind="charter",
        charter=None,
        allowed=[{"action": "charter"}],
        profile={"domain": "se", "research_type": "ablation"},
    )
    charter = decision(
        "charter",
        charter={
            "objectives": ["O"],
            "success_criteria": ["S"],
            "profile": {"domain": "ml", "research_type": "comparative_benchmark"},
        },
    )
    result, _ = await _run(req, [call("decide", **charter)])
    assert result.decision.charter.profile.domain == "se"
    assert result.decision.charter.profile.research_type == "ablation"
    assert result.handoff == ["Prioritise H1"]


async def test_the_pi_never_chooses_the_domain_even_when_the_platform_set_none():
    req = request(kind="charter", charter=None, allowed=[{"action": "charter"}])
    assert req.profile.domain is None
    charter = decision(
        "charter",
        charter={
            "objectives": ["O"],
            "success_criteria": ["S"],
            "profile": {"domain": "ml", "research_type": "ablation"},
        },
    )
    result, _ = await _run(req, [call("decide", **charter)])
    assert result.decision.charter.profile.domain is None
    assert result.decision.charter.profile.research_type == "ablation"


async def test_a_charter_with_the_old_question_and_constraints_keys_is_read_without_them():
    req = request(kind="charter", charter=None, allowed=[{"action": "charter"}])
    charter = decision(
        "charter",
        charter={
            "question": "A question the PI must not own?",
            "motivation": "Because.",
            "constraints": ["Do not touch the GPU."],
            "objectives": ["O"],
            "success_criteria": ["S"],
            "assumptions": ["Accuracy is the metric."],
        },
    )
    result, _ = await _run(req, [call("decide", **charter)])
    written = result.decision.charter.model_dump()
    assert written["assumptions"] == ["Accuracy is the metric."]
    assert not {"question", "motivation", "constraints"} & written.keys()


@pytest.mark.parametrize(
    ("kind", "accepted"),
    [("test", True), ("compare", True), ("explain", False), ("explore_dataset", False)],
)
async def test_confirmatory_posture_needs_the_intent_test_or_compare(kind, accepted):
    case = CASE | {
        "intent": {"kind": kind, "text": "Decide whether to fund the project."},
        "dataset_version_id": "d1",
    }
    req = request(kind="charter", case=case, charter=None, allowed=[{"action": "charter"}])
    confirmatory = decision(
        "charter",
        charter={"objectives": ["O"], "success_criteria": ["S"], "risk_posture": "confirmatory"},
    )
    exploratory = decision("charter", charter={"objectives": ["O"], "success_criteria": ["S"]})
    result, lead = await _run(req, [call("decide", **confirmatory), call("decide", **exploratory)])
    if accepted:
        assert result.decision.charter.risk_posture == "confirmatory"
        assert len(lead.calls) == 1
    else:
        assert "needs the intent `test` or `compare`" in lead.observations()[0]
        assert result.decision.charter.risk_posture == "exploratory"


def test_the_prompts_state_the_rules_the_guards_enforce():
    from logos_oversight.deliberation import prompt

    text = " ".join(prompt("charter").split())
    assert "when the intent is `test` or `compare`" in text
    assert "the intents `explain` and `explore_dataset`" in text
    assert "`open_questions`: only in `light` mode, at most 5" in text
    assert "In `auto` mode it must be empty" in text
    assert "do not ask again any question already answered" in text
    close = " ".join(prompt("close").split())
    assert "list every one by version with its reason" in close
    assert "Make a claim about every primary result" in close


def _charter_with(questions):
    return decision(
        "charter",
        charter={"objectives": ["O"], "success_criteria": ["S"], "open_questions": questions},
    )


def _charter_request(mode, **case_extra):
    return request(
        kind="charter",
        case=CASE | case_extra,
        charter=None,
        interaction_mode=mode,
        allowed=[{"action": "charter"}],
    )


async def _rejected_then_fixed(req, questions):
    fixed = decision("charter", charter={"objectives": ["O"], "success_criteria": ["S"]})
    return await _run(req, [call("decide", **_charter_with(questions)), call("decide", **fixed)])


async def test_light_mode_may_ask_the_researcher_questions():
    questions = ["Who will read the result?", "Which GPU do you have?"]
    result, lead = await _run(
        _charter_request("light"), [call("decide", **_charter_with(questions))]
    )
    assert result.decision.charter.open_questions == questions
    assert len(lead.calls) == 1


async def test_auto_mode_asks_nothing():
    result, lead = await _rejected_then_fixed(
        _charter_request("auto"), ["Who will read the result?"]
    )
    assert "empty in auto mode" in lead.observations()[0]
    assert "`assumptions`" in lead.observations()[0]
    assert result.decision.charter.open_questions == []


async def test_a_charter_with_more_than_five_questions_is_sent_back():
    result, lead = await _rejected_then_fixed(
        _charter_request("light"), [f"Question number {i}?" for i in range(6)]
    )
    assert "at most 5 open_questions" in lead.observations()[0]
    assert result.decision.charter.open_questions == []


async def test_a_question_the_researcher_already_answered_is_not_asked_again():
    clarifications = [{"question": "Who will read the result?", "answer": "The ethics board."}]
    req = _charter_request("light", clarifications=clarifications)
    result, lead = await _rejected_then_fixed(req, ["who will READ the result"])
    assert "already answered" in lead.observations()[0]
    assert result.decision.charter.open_questions == []
    # a new question is accepted
    result, lead = await _run(req, [call("decide", **_charter_with(["Which GPU do you have?"]))])
    assert result.decision.charter.open_questions == ["Which GPU do you have?"]
    assert len(lead.calls) == 1


async def test_a_question_too_long_to_answer_is_sent_back():
    result, lead = await _rejected_then_fixed(_charter_request("light"), ["Why " + "x" * 600])
    assert "at most 500 characters" in lead.observations()[0]
    assert result.decision.charter.open_questions == []


async def test_a_charter_passed_as_json_text_is_read():
    charter = {"objectives": ["O"], "success_criteria": ["S"], "open_questions": ["Which GPU?"]}
    result, lead = await _run(
        _charter_request("light"),
        [call("decide", **decision("charter", charter=json.dumps(charter)))],
    )
    assert result.decision.charter.open_questions == ["Which GPU?"]
    assert len(lead.calls) == 1


async def test_a_charter_that_is_not_an_object_is_sent_back_not_crashed():
    fixed = decision("charter", charter={"objectives": ["O"], "success_criteria": ["S"]})
    result, lead = await _run(
        _charter_request("light"),
        [call("decide", **decision("charter", charter="see above")), call("decide", **fixed)],
    )
    assert "`charter` must be an object" in lead.observations()[0]
    assert result.decision.charter.objectives == ["O"]


async def test_the_briefing_shows_the_clarifications_and_the_amendments():
    case = CASE | {
        "version": 3,
        "clarifications": [{"question": "Who will read it?", "answer": "The ethics board."}],
        "amendments": AMENDMENTS,
    }
    start = briefing(request(case=case), "(no artifacts)")
    assert (
        "Clarification (the researcher answered your question): Who will read it? -> "
        "The ethics board." in start
    )
    assert (
        "case:amendments[0]: version 2 (2026-10-22) changed constraints: The GPU budget doubled."
        in start
    )
    assert "case:amendments[1]: version 3 (2026-10-22) changed context:" in start


async def test_the_briefing_shows_the_researchers_case_and_the_pis_charter_apart():
    start = briefing(request(), "(no artifacts)")
    assert "Intent (test): Decide whether to fund a retrieval-hardening project." in start
    assert "Problem (researcher): Do misleading retrieved passages raise QA error" in start
    assert "Context: We deploy small QA models behind a retriever." in start
    assert "case:constraints[1]: At most one GPU-day per experiment." in start
    assert "Reference: 10.1000/xyz123 (closest prior work)" in start
    assert "Domains: ml" in start and "Dataset: none." in start
    assert "Topic given" not in start
    charter = start.split("# Charter")[1].split("# Situation")[0]
    assert "charter:objectives[0]: Falsifiable hypotheses" in charter
    assert "Do misleading" not in charter and "case:constraints" not in charter


async def test_the_briefing_says_when_the_dataset_stage_will_choose_the_problem():
    case = CASE | {
        "status": "draft",
        "intent": {"kind": "explore_dataset", "text": "Find what this survey can answer."},
        "problem": None,
        "dataset_version_id": "dv-1",
    }
    start = briefing(request(case=case), "(no artifacts)")
    assert "Problem: not chosen yet: the dataset stage will choose it." in start
    assert "Dataset: the researcher attached one." in start


async def test_failure_kind_sees_the_failure():
    situation = request().situation.model_dump(mode="json") | {
        "failure": {"code": "engine_restarted", "message": "The engine restarted."}
    }
    req = request(
        kind="failure", situation=situation, allowed=[{"action": "rerun"}, {"action": "stop"}]
    )
    result, lead = await _run(req, [call("decide", **decision("rerun", note="Transient restart."))])
    assert result.decision.action == "rerun"
    assert "engine_restarted: The engine restarted." in lead.calls[0][1]["content"]


async def test_nested_objects_passed_as_json_strings_are_accepted():
    req, artifacts = _hypothesis_request()
    as_text = ACCEPT_13 | {"decision": json.dumps(ACCEPT_13["decision"])}
    result, _ = await _run(req, [call("decide", **as_text)], artifacts)
    assert result.decision.selection == {"hypothesis_ids": ["H1", "H3"]}


async def test_decide_lifts_arguments_nested_in_the_decision():
    req, artifacts = _hypothesis_request()
    nested = {
        "decision": ACCEPT_13["decision"] | {k: v for k, v in ACCEPT_13.items() if k != "decision"}
    }
    result, _ = await _run(req, [call("decide", **nested)], artifacts)
    assert result.decision.action == "accept"
    assert result.rationale == ACCEPT_13["rationale"]


# -- workspace and briefing ----------------------------------------------------------------


async def test_catalogue_marks_the_current_attempt():
    content = blob(HYPOTHESES)
    current = ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary") | {
        "stage_run_id": "s2"
    }
    earlier = ref("a0", content, schema="hypothesis.hypotheses/v1", role="primary") | {
        "stage_run_id": "s1"
    }
    req = request(artifacts=[current, earlier])
    ws = Workspace(req.artifacts, KEY, current_stage_run="s2")
    catalog = ws.catalog()
    assert (
        "a1: hypothesis.hypotheses/v1 v1, role=primary, stage=hypothesis, current attempt"
        in catalog
    )
    assert (
        "a0: hypothesis.hypotheses/v1 v1, role=primary, stage=hypothesis, earlier attempt"
        in catalog
    )


def test_briefing_states_today():
    from datetime import date

    req, _ = _hypothesis_request()
    assert "Today is 2026-10-15 (UTC)" in briefing(req, "(no artifacts)", date(2026, 10, 15))


async def test_the_current_attempts_review_wins_over_an_earlier_higher_version():
    content = blob(HYPOTHESES)
    old, new = blob(FINDINGS_BLOCKED), blob(ON_H1)
    req = request(
        artifacts=[
            ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary"),
            ref("r0", old, schema="review.findings/v1", role="review")
            | {"version": 4, "stage_run_id": "s1"},
            ref("r1", new, schema="review.findings/v1", role="review") | {"stage_run_id": "s2"},
        ]
    )
    ws = Workspace(
        req.artifacts,
        KEY,
        current_stage_run="s2",
        transport=FakePlatform({"a1": content, "r0": old, "r1": new}).transport,
    )
    assert await ws.blocked("hypothesis") == (False, {"H1"})
    status = await ws.review_status("hypothesis")
    assert status.startswith("Latest independent review: blocking findings on H1; without one:")
    assert "H1," not in status.split("without one:")[1]


async def test_no_fallback_to_an_earlier_attempts_review():
    content, old = blob(HYPOTHESES), blob(FINDINGS_BLOCKED)
    req = request(
        artifacts=[
            ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary")
            | {"stage_run_id": "s2"},
            ref("a0", content, schema="hypothesis.hypotheses/v1", role="primary")
            | {"stage_run_id": "s1", "version": 3},
            ref("r0", old, schema="review.findings/v1", role="review")
            | {"version": 4, "stage_run_id": "s1"},
        ]
    )
    ws = Workspace(
        req.artifacts,
        KEY,
        current_stage_run="s2",
        transport=FakePlatform({"a1": content, "a0": content, "r0": old}).transport,
    )
    assert await ws.blocked("hypothesis") is None
    assert await ws.current_ids("hypothesis") == ["H1", "H2", "H3"]


async def test_a_risk_line_must_name_the_exact_finding_and_hypothesis():
    from logos_oversight.guards import _named

    assert _named("H1", {"F2"}, ["H1 (F2): split by source"])
    assert not _named("H1", {"F2"}, ["H1 (F21): split by source"])
    assert not _named("H1", {"F2"}, ["H10 (F2): split by source"])
    assert not _named("H1", {"F2"}, ["H1: split by source"])


async def test_briefing_survives_an_unreadable_review():
    content = blob(HYPOTHESES)
    req = request(
        artifacts=[
            ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary"),
            ref("r1", b"{}", schema="review.findings/v1", role="review"),
        ]
    )
    ws = Workspace(req.artifacts, KEY, transport=FakePlatform({"a1": content}).transport)
    assert await ws.review_status("hypothesis") is None


async def test_the_briefing_names_an_incomplete_review_instead_of_calling_it_clean():
    # An engine whose reviewer failed sends one blocking needs_evidence finding on the whole
    # document; it blocks no hypothesis, but "no blocking finding" would hide it.
    incomplete = FINDINGS_BLOCKED | {
        "findings": [
            FINDINGS_BLOCKED["findings"][0]
            | {
                "finding_id": "F1-3",
                "anchor": {"locator": "document:hypotheses"},
                "kind": "needs_evidence",
            }
        ]
    }
    req, artifacts = _blocked_request(incomplete)
    ws = Workspace(req.artifacts, KEY, transport=FakePlatform(artifacts).transport)
    assert await ws.blocked("hypothesis") == (False, set())
    status = await ws.review_status("hypothesis")
    assert status == (
        "Latest independent review: no blocking finding. "
        "Open on the whole artifact, not fixable by revising: F1-3."
    )


def test_briefing_shows_the_case_version_each_stage_ran_on():
    from logos_contract import PipelineStageView

    from tests.helpers import request

    req = request()
    req.situation.pipeline = [
        PipelineStageView(
            stage_key="hypothesis", engine="hypothesis", status="ACCEPTED", case_version=2
        ),
        PipelineStageView(stage_key="experiment_design", engine="experiment_design"),
    ]
    text = briefing(req, "")
    assert f"Case version {req.case.version} (" in text
    assert "hypothesis (engine hypothesis): status=ACCEPTED, ran on case version 2" in text
    assert "experiment_design (engine experiment_design): status=not started\n" in text


# -- Evidence guard ----------------------------------------------------------------------------


def _record(record_id, verdict="not_supported"):
    return {
        "record_id": record_id,
        "analysis_id": record_id.split("/")[1],
        "verdict": verdict,
        "grade": "B",
        "p_adj": 0.2,
    }


def _records_doc():
    return {
        "schema": "evidence.records/v1",
        "engine_run_id": "e1",
        "records": [_record("e1/X1"), _record("e1/X2", "supported")],
    }


def _bundle(step):
    """The evidence bundle of the execution stage; its next step is the one code computed."""
    return blob(EvidenceBundle(id="b1", version=1, next_step=step).model_dump(mode="json"))


def _evidence_request(doc=None, *, reviewed=True, step=NextStepKind.revise_plan):
    records, review = blob(doc or _records_doc()), blob(FINDINGS_BLOCKED)
    refs = [ref("e1", records, schema="evidence.records/v1", role="primary")]
    bundle = _bundle(step)
    refs.append(ref("b1", bundle, schema="execution.bundle/v1", role="other"))
    if reviewed:  # a blocking fix finding lets the stage be sent back
        refs.append(ref("r1", review, schema="review.findings/v1", role="review"))
    for each in refs:
        each["stage_key"] = "execution"
    req = request(
        artifacts=refs,
        allowed=[
            {"action": "accept"},
            {"action": "send_back", "targets": ["hypothesis", "experiment_design", "execution"]},
            {"action": "rerun"},
        ],
    )
    situation = req.situation.model_copy(update={"stage_key": "execution"})
    return req.model_copy(update={"situation": situation}), {
        "e1": records,
        "r1": review,
        "b1": bundle,
    }


def _back(note, **fields):
    return decision("send_back", target_stage_key="hypothesis", note=note, **fields)


CITE = "must cite a record_id from the records"


async def test_a_send_back_after_an_evidence_stage_that_cites_a_record_passes():
    req, artifacts = _evidence_request()
    result, _ = await _run(req, [call("decide", **_back("e1/X1 is not supported."))], artifacts)
    assert result.decision.action == "send_back"


@pytest.mark.parametrize("note", ["The result is weak.", "e1/X9 is weak.", "e1/X10 is weak."])
async def test_a_send_back_that_cites_no_record_of_the_artifact_is_refused(note):
    req, artifacts = _evidence_request()
    replies = [call("decide", **_back(note)), call("decide", **_back("e1/X2 is thin."))]
    result, lead = await _run(req, replies, artifacts)
    assert CITE in lead.observations()[0]
    assert result.decision.action == "send_back"


async def test_a_cited_send_back_needs_no_fixable_review_finding():
    req, artifacts = _evidence_request(reviewed=False)
    follows = decision(
        "send_back", target_stage_key="experiment_design", note="e1/X1 is not supported."
    )
    result, lead = await _run(req, [call("decide", **follows)], artifacts)
    assert lead.observations() == []
    assert result.decision.action == "send_back"


async def test_a_rerun_must_cite_a_record_too():
    req, artifacts = _evidence_request()
    replies = [
        call("decide", **decision("rerun", note="Run it again.")),
        call("decide", **decision("rerun", note="Run e1/X1 again; why: the job was cut short.")),
    ]
    result, lead = await _run(req, replies, artifacts)
    assert CITE in lead.observations()[0]
    assert result.decision.action == "rerun"


async def test_a_departure_from_the_suggested_step_needs_a_note():
    req, artifacts = _evidence_request(reviewed=False)
    replies = [call("decide", **decision("accept")), call("decide", **decision("accept", note="x"))]
    result, lead = await _run(req, replies, artifacts)
    assert (
        "departs from the suggested next step (revise_plan); say why in note"
        in lead.observations()[0]
    )
    assert result.decision.action == "accept"


async def test_a_different_target_is_a_departure():
    req, artifacts = _evidence_request()
    argued = _back("e1/X1: the hypothesis is the problem.")
    result, lead = await _run(req, [call("decide", **argued)], artifacts)
    assert lead.observations() == []
    assert result.decision.target_stage_key == "hypothesis"


async def test_an_escalation_after_an_evidence_stage_needs_no_citation_or_departure_note():
    req, artifacts = _evidence_request(reviewed=False)
    ask = decision("accept") | {
        "escalate": {"reason_code": "cannot_decide", "message": "The researcher must choose."}
    }
    result, lead = await _run(req, [call("decide", **ask)], artifacts)
    assert lead.observations() == []
    assert result.decision.action == "accept"
    assert result.escalate is not None


async def test_an_accept_that_matches_the_suggestion_needs_no_note():
    req, artifacts = _evidence_request(reviewed=False, step=NextStepKind.write_paper)
    result, _ = await _run(req, [call("decide", **ACCEPT_13)], artifacts)
    assert result.decision.action == "accept"


async def test_a_send_back_to_the_stage_itself_counts_as_a_rerun_and_departs_from_a_proceed():
    req, artifacts = _evidence_request(step=NextStepKind.write_paper)
    again = decision(
        "send_back", target_stage_key="execution", note="e1/X1: the job was cut short."
    )
    result, lead = await _run(req, [call("decide", **again)], artifacts)
    assert lead.observations() == []
    assert result.decision.target_stage_key == "execution"


async def test_a_departing_send_back_needs_a_fixable_review_finding():
    req, artifacts = _evidence_request(reviewed=False)
    replies = [
        call("decide", **_back("e1/X1: the hypothesis is the problem.")),
        call("decide", **decision("accept", note="e1/X1 stands; nothing to fix here.")),
    ]
    result, lead = await _run(req, replies, artifacts)
    assert "cannot be fixed by revising this stage" in lead.observations()[0]
    assert result.decision.action == "accept"


async def test_an_evidence_artifact_without_records_needs_no_citation():
    doc = _records_doc() | {"records": []}
    req, artifacts = _evidence_request(doc)
    result, lead = await _run(req, [call("decide", **_back("Seal the plan first."))], artifacts)
    assert lead.observations() == []
    assert result.decision.action == "send_back"


async def test_a_stage_without_records_needs_no_citation():
    req, artifacts = _blocked_request()
    result, _ = await _run(req, [call("decide", **SEND_BACK)], artifacts)
    assert result.decision.action == "send_back"


def test_the_stage_outcome_prompt_states_the_evidence_rules():
    from logos_oversight.deliberation import prompt

    text = " ".join(prompt("stage_outcome").split())
    assert "must cite at least one `record_id`" in text
    assert "must say why you depart from the suggested step" in text
    assert "follows the suggested step acts on that evidence" in text
    assert "counts as `rerun`" in text


# -- Notes and selection size -------------------------------------------------------------------


WORDS = ["zero", "one", "two", "three", "four", "five"]


def _note(n: int):
    return call("write_note", kind="lesson", text=f"Lesson {WORDS[n]} for later.")


async def test_a_fifth_note_is_refused_with_the_limit_and_the_first_four_are_kept():
    req, artifacts = _hypothesis_request()
    notes = [_note(n) for n in range(1, 6)]
    result, lead = await _run(
        req, [*notes, call("decide", **(ACCEPT_13 | {"notebook": []}))], artifacts
    )
    assert lead.observations()[4].endswith(
        "at most 4 notes per consultation; keep only what helps later"
    )
    texts = [n.text for n in result.notebook]
    assert [f"Lesson {WORDS[n]} for later." for n in range(1, 5)] == texts[:4]
    assert "Lesson five for later." not in texts


async def test_notes_in_the_decision_that_pass_the_limit_are_refused_not_cut():
    req, artifacts = _hypothesis_request()
    five = [{"kind": "lesson", "text": f"Lesson {WORDS[n]}."} for n in range(5)]
    four = five[:4]
    result, lead = await _run(
        req,
        [
            call("decide", **(ACCEPT_13 | {"notebook": five})),
            call("decide", **(ACCEPT_13 | {"notebook": four})),
        ],
        artifacts,
    )
    assert "at most 4 notes per consultation" in lead.observations()[0]
    assert len(result.notebook) == 4


async def test_notes_written_before_decide_count_toward_the_limit():
    req, artifacts = _hypothesis_request()
    three = [{"kind": "lesson", "text": f"Lesson {WORDS[n]}."} for n in range(3)]
    ok = [three[0]]
    result, lead = await _run(
        req,
        [
            _note(1),
            _note(2),
            call("decide", **(ACCEPT_13 | {"notebook": three})),
            call("decide", **(ACCEPT_13 | {"notebook": ok})),
        ],
        artifacts,
    )
    assert "2 already written" in lead.observations()[2]
    assert len(result.notebook) == 3


@pytest.mark.parametrize("text", ["", "   \n"])
async def test_an_empty_note_is_refused(text):
    req, artifacts = _hypothesis_request()
    result, lead = await _run(
        req,
        [call("write_note", kind="risk", text=text), call("decide", **ACCEPT_13)],
        artifacts,
    )
    assert "must not be empty" in lead.observations()[0]
    assert [n.text for n in result.notebook] == ["One hypothesis is too risky"]


async def test_an_empty_or_long_note_in_the_decision_is_refused():
    req, artifacts = _hypothesis_request()
    empty = ACCEPT_13 | {"notebook": [{"kind": "lesson", "text": " "}]}
    long = ACCEPT_13 | {"notebook": [{"kind": "lesson", "text": "x" * 601}]}
    _, lead = await _run(
        req,
        [call("decide", **empty), call("decide", **long), call("decide", **ACCEPT_13)],
        artifacts,
    )
    assert "must not be empty" in lead.observations()[0]
    assert "at most 600 characters" in lead.observations()[1]


async def test_a_note_above_the_length_limit_is_refused_not_cut():
    req, artifacts = _hypothesis_request()
    result, lead = await _run(
        req,
        [call("write_note", kind="risk", text="x" * 601), call("decide", **ACCEPT_13)],
        artifacts,
    )
    assert "at most 600 characters" in lead.observations()[0]
    assert all(len(n.text) <= 600 for n in result.notebook)
    assert not any(n.text.startswith("xxx") for n in result.notebook)


async def test_a_note_never_enters_the_trace_summary():
    req, artifacts = _hypothesis_request()
    secret = "ROW-seventeen has a large value\nsecond line"
    result, _ = await _run(
        req, [call("write_note", kind="risk", text=secret), call("decide", **ACCEPT_13)], artifacts
    )
    assert [t.summary for t in result.trace if t.tool == "write_note"] == ["noted a risk"]


async def test_a_selection_of_one_out_of_several_is_refused_and_two_pass():
    req, artifacts = _hypothesis_request()
    one = decision("accept", selection={"hypothesis_ids": ["H1"]})
    two = decision("accept", selection={"hypothesis_ids": ["H1", "H2"]})
    result, lead = await _run(req, [call("decide", **one), call("decide", **two)], artifacts)
    assert "select at least 2 items of ['H1', 'H2', 'H3']" in lead.observations()[0]
    assert result.decision.selection == {"hypothesis_ids": ["H1", "H2"]}


async def test_a_stage_that_offers_one_item_may_have_that_one_selected():
    content = blob({"hypotheses": HYPOTHESES["hypotheses"][:1]})
    req = request(artifacts=[ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary")])
    one = decision("accept", selection={"hypothesis_ids": ["H1"]})
    result, lead = await _run(req, [call("decide", **one)], {"a1": content})
    assert lead.observations() == []
    assert result.decision.selection == {"hypothesis_ids": ["H1"]}


def _set_request(count: int, notebook: list[dict] | None = None, ids: list[str] | None = None):
    entries = [
        {
            "statement": f"Hypothesis {i}.",
            "claim_key": f"x{i}|y|>0",
            "claim_type": "association",
            "primary": i == 1,
            "contribution_type": "extension",
            "origin": "data",
            "falsification": "w" * 600,
            **({"id": ids[i - 1]} if ids else {}),
        }
        for i in range(1, count + 1)
    ]
    content = blob({"id": "hypothesis-set", "version": 1, "pinned": {}, "hypotheses": entries})
    overrides = {"notebook": notebook} if notebook else {}
    req = request(
        artifacts=[ref("s1", content, schema="hypothesis.set/v1", role="other")], **overrides
    )
    return req, {"s1": content}


async def test_the_briefing_counts_the_hand_off_hypotheses_by_code_whatever_the_notebook_says():
    stale = [
        {
            "at": "2026-11-02T20:28:00Z",
            "kind": "brief",
            "actor": "pi",
            "text": "I recommend accepting H1, H2, H3, and H4; I do not advance H5.",
        }
    ]
    req, artifacts = _set_request(5, stale)
    _, lead = await _run(req, [call("decide", **ACCEPT_13)], artifacts)
    first = lead.calls[0][-1]["content"]
    assert "Hypothesis hand-off (hypothesis.set v1): 5 hypotheses" in first
    assert "H5 x5|y|>0" in first and "H1 x1|y|>0 (primary)" in first
    assert "does not change this set" in first
    # Positive control: the notebook text is in the same briefing, and the count is not read
    # from it.
    assert "I do not advance H5" in first


async def test_the_briefing_names_a_hand_off_hypothesis_by_its_own_id():
    req, artifacts = _set_request(3, ids=["H1", "H2", "H4"])
    _, lead = await _run(req, [call("decide", **ACCEPT_13)], artifacts)
    first = lead.calls[0][-1]["content"]
    assert "H4 x3|y|>0" in first and "H3 x3|y|>0" not in first
    assert "H1 x1|y|>0 (primary)" in first


async def test_the_briefing_has_no_hand_off_line_without_a_hypothesis_set():
    req, artifacts = _hypothesis_request()
    _, lead = await _run(req, [call("decide", **ACCEPT_13)], artifacts)
    assert "Hypothesis hand-off" not in lead.calls[0][-1]["content"]
