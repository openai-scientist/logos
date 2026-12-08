import tempfile
from pathlib import Path

import pytest
from logos_contract.handoff import EvidenceBundle, NextStepKind

from logos_oversight.deliberation import DeliberationError, deliberate
from logos_oversight.tools import Session
from logos_oversight.workspace import Workspace
from tests.helpers import (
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
)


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


async def test_step_limit_fails_the_consultation():
    req, artifacts = _hypothesis_request()
    with pytest.raises(DeliberationError) as error:
        await _run(req, [call("list_artifacts")] * 24, artifacts)
    assert error.value.code == "step_limit"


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


NO_SEND_BACK = [{"action": "accept", "selection_key": "hypothesis_ids"}]


# -- Leaving the stage --------------------------------------------------------------------


SUBSET = {"options_considered": [{"action": "accept", "summary": "All", "why_not": "Not enough"}]}
STOP = decision("stop", note="Cannot proceed.") | SUBSET


async def test_escalation_always_allows_leaving_the_stage():
    findings = ON_H1 | {"findings": [ON_H1["findings"][0] | {"kind": "needs_evidence"}]}
    req, artifacts = _blocked_request(findings)
    escalated = STOP | {
        "escalate": {"reason_code": "cannot_decide", "message": "A license is unverified."}
    }
    result, _ = await _run(req, [call("decide", **escalated)], artifacts)
    assert result.decision.action == "stop" and result.escalate is not None


# -- Selection briefing ------------------------------------------------------------------------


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


# -- kinds ---------------------------------------------------------------------------------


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


# -- workspace and briefing ----------------------------------------------------------------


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


async def test_the_briefing_says_a_review_did_not_run_when_the_stage_published_none():
    # a review nobody answered has no finding; the briefing must not read it as a clean stage
    not_done = FINDINGS_BLOCKED | {
        "findings": [],
        "passed": True,
        "incomplete": "Skeptic: ProviderUnavailable: timed out",
    }
    req, artifacts = _blocked_request(not_done)
    ws = Workspace(req.artifacts, KEY, transport=FakePlatform(artifacts).transport)
    status = await ws.review_status("hypothesis")
    assert status.startswith("Latest independent review: NOT DONE (Skeptic: Provider")
    assert "no blocking finding" in status.splitlines()[1]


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


async def test_a_departure_from_the_suggested_step_needs_a_note():
    req, artifacts = _evidence_request(reviewed=False)
    replies = [call("decide", **decision("accept")), call("decide", **decision("accept", note="x"))]
    result, lead = await _run(req, replies, artifacts)
    assert (
        "departs from the suggested next step (revise_plan); say why in note"
        in lead.observations()[0]
    )
    assert result.decision.action == "accept"


# -- Notes and selection size -------------------------------------------------------------------


# -- One step at a stage outcome ---------------------------------------------------------------


ONE_STEP = {"settings": {}, "allowed": NO_SEND_BACK}
KNOWN_RISK = "Known risk H1 (F2 leakage): the plan must split by source before tuning."


async def test_a_stage_outcome_is_one_model_call_that_records_accept_with_handoff():
    req, artifacts = _blocked_request(obligations=[_obligation("R1", "open")], **ONE_STEP)
    accept = ACCEPT_13 | {"handoff": [KNOWN_RISK]}
    result, lead = await _run(req, [call("decide", **accept)], artifacts)

    assert len(lead.calls) == 1
    assert lead.tool_names == [["decide"]]
    assert lead.choices == [{"type": "function", "function": {"name": "decide"}}]
    assert result.decision.action == "accept"
    assert result.decision.selection == {"hypothesis_ids": ["H1", "H3"]}
    assert result.handoff == [KNOWN_RISK]
    brief = lead.calls[0][1]["content"]
    # What the loop read with its tools is in the briefing: the items, the review, the risks.
    assert "You answer in one step" in brief
    assert "Retrieval of misleading passages raises error by 5 points." in brief
    assert "F2 [blocking/other] @ item:H1/statement: Leakage" in brief
    assert "R1 [open] from hypothesis (H1, F2) for experiment_design" in brief
