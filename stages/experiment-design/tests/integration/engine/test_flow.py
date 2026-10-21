"""The engine end to end through its HTTP app, a FakePlatform and a scripted model."""

import asyncio
import hashlib
import json
import threading

import pytest
from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    EXPERIMENT_DESIGN_RESOURCES,
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
)
from logos_engine.testing.harness import keys

from logos_experiment_design.engine import ENGINE_KEY, build_spec
from tests.integration.engine.conftest import MAJOR, create, workspace

pytestmark = pytest.mark.slow

FINDING = {
    "finding_id": "R1",
    "anchor": {"locator": "exp_plan.md#design"},
    "severity": "major",
    "issue": "Describe the control arm",
    "author": "researcher",
}
STEPS = ["understand", "ground", "design", "critique", "verify", "lock"]


async def _published(h, run_id):
    state = await h.wait_phase(run_id, "published", timeout=60)
    await h.wait_delivered(run_id)
    return state


def _primary(h):
    (found,) = [(m, c) for m, c in h.platform.artifacts.values() if m.primary]
    return found


async def _next_gate(h, run_id, previous=None, timeout=60.0):
    async with asyncio.timeout(timeout):
        while True:
            gate = (await h.state(run_id))["open_gate"]
            if gate and gate["gate_id"] != previous:
                return gate
            await asyncio.sleep(0.01)


def _events(ws, kind):
    lines = (ws / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [e["data"] for e in map(json.loads, lines) if e["kind"] == kind]


def _ask_once(role, body):
    if role == "framing" and not _ask_once.asked:
        _ask_once.asked = True
        body |= {"needs_input": True, "question": "Which population?", "options": ["A", "B"]}
    return body


def _final_check_always_has_a_major(role, body):
    if role == "final_check":
        body["findings"] = [MAJOR]
    return body


def test_spec_declares_the_six_steps_their_loops_and_gates(tmp_path):
    spec = build_spec(tmp_path)
    assert [s.key for s in spec.steps] == STEPS
    assert dict(spec.edges) == {
        "ground": ["ground"],
        "critique": ["critique", "understand"],
        "verify": ["critique", "understand"],
    }
    assert [(g.key, g.after_step, sorted(m.value for m in g.modes)) for g in spec.gates] == [
        ("resources_review", "ground", ["light"]),
        ("plan_review", "verify", ["light"]),
    ]
    assert spec.engine_key == "experiment_design" and spec.stage_keys == [ENGINE_KEY]
    assert spec.output_schemas["exp_plan.md"] == EXPERIMENT_DESIGN_EXP_PLAN
    assert spec.primary_artifact == "exp_plan.md"


async def test_auto_publishes_the_exact_plan_without_a_gate(make):
    h = await make()
    run_id = await create(h, "auto")
    await _published(h, run_id)
    assert "run.gate_opened" not in h.platform.types()
    steps = [e.step_key for e in h.platform.of_type("run.step_changed")]
    assert steps == STEPS
    meta, content = _primary(h)
    reviewed = (workspace(h, run_id) / "stage-07" / "exp_plan.md").read_bytes()
    assert content == reviewed and meta.schema_id == EXPERIMENT_DESIGN_EXP_PLAN
    assert meta.metadata["review_complete"] is True
    # the experiment index went up too, bound to exactly these bytes
    (index,) = [
        c
        for m, c in h.platform.artifacts.values()
        if m.schema_id == EXPERIMENT_DESIGN_EXPERIMENT_INDEX
    ]
    assert json.loads(index)["plan_sha256"] == hashlib.sha256(content).hexdigest()
    publication = json.loads((workspace(h, run_id) / "stage-07" / "publication.json").read_text())
    assert publication["scientific_status"] == "reviewed_complete"
    cost = h.platform.of_type("run.cost")[-1].payload["usage"]
    assert cost["stage"]["input_tokens"] > 0 and cost["review"]["input_tokens"] > 0
    # the activity of the workspace reaches the Platform
    assert {
        "experiment_design.agent.started",
        "experiment_design.agent.accepted",
        "experiment_design.route.decided",
    } <= set(h.platform.types())
    # the review is published with findings that point at an uploaded draft
    (review_meta, report) = _of_schema(h, REVIEW_FINDINGS)[-1]
    draft_meta, draft = h.platform.artifact(report["reviewed_artifact_id"])
    assert draft_meta.schema_id == EXPERIMENT_DESIGN_EXP_PLAN and draft_meta.primary is False
    assert draft == reviewed
    completed = h.platform.of_type("review.completed")[-1].payload
    assert completed["artifact_id"] == _id_of(h, review_meta)
    assert completed["passed"] is report["passed"] and completed["round"] == report["round"]


async def test_light_opens_the_resources_gate_then_the_plan_gate(make):
    h = await make()
    run_id = await create(h, "light")
    gate = await _next_gate(h, run_id)
    assert gate["kind"] == "artifact_review" and gate["step_key"] == "ground"
    assert h.platform.artifact(gate["artifact_ids"][0])[0].schema_id == EXPERIMENT_DESIGN_RESOURCES
    assert (await h.answer(run_id, gate["gate_id"])).status_code == 200
    plan_gate = await _next_gate(h, run_id, gate["gate_id"])
    assert plan_gate["step_key"] == "verify"
    draft_meta, draft = h.platform.artifact(plan_gate["artifact_ids"][0])
    assert draft_meta.primary is False and draft_meta.schema_id == EXPERIMENT_DESIGN_EXP_PLAN
    await h.answer(run_id, plan_gate["gate_id"], decided_by="u1")
    await _published(h, run_id)
    assert _primary(h)[1] == draft  # approval changes nothing in the plan
    publication = json.loads((workspace(h, run_id) / "stage-07" / "publication.json").read_text())
    assert publication["approval"] == "approved"
    assert h.platform.types().count("run.gate_opened") == 2


async def test_comment_at_the_plan_gate_revises_and_reopens_it(make):
    h = await make()
    run_id = await create(h, "light")
    first = await _next_gate(h, run_id)
    await h.answer(run_id, first["gate_id"])
    gate = await _next_gate(h, run_id, first["gate_id"])
    draft = h.platform.artifact(gate["artifact_ids"][0])[1]
    reply = await h.answer(run_id, gate["gate_id"], action="comment", findings=[FINDING])
    assert reply.status_code == 200
    again = await _next_gate(h, run_id, gate["gate_id"])
    revised = h.platform.artifact(again["artifact_ids"][0])[1]
    assert revised != draft
    await h.answer(run_id, again["gate_id"])
    await _published(h, run_id)
    requests = [
        r
        for r in _events(workspace(h, run_id), "researcher.response")
        if r["action"] == "REQUEST_CHANGES"
    ]
    assert len(requests) == 1 and "Describe the control arm" in requests[0]["text"]
    assert _primary(h)[1] == revised


async def test_a_change_request_the_runner_declines_keeps_the_reviewed_plan(make):
    """Audit of live6: a declined change request rewound the workspace, published the S3 draft."""
    h = await make(max_refinements=0)  # verify->critique allows exactly one researcher change
    run_id = await create(h, "light")
    first = await _next_gate(h, run_id)
    await h.answer(run_id, first["gate_id"])
    gate = await _next_gate(h, run_id, first["gate_id"])
    await h.answer(run_id, gate["gate_id"], action="comment", findings=[FINDING])
    second = await _next_gate(h, run_id, gate["gate_id"])
    revised = h.platform.artifact(second["artifact_ids"][0])[1]
    await h.answer(run_id, second["gate_id"], action="comment", findings=[FINDING])
    await _published(h, run_id)
    assert _primary(h)[1] == revised
    stops = _events(workspace(h, run_id), "workflow.stop")
    assert any("allowance is used up" in stop["reason"] for stop in stops)


async def test_a_question_nobody_answers_becomes_an_assumption_and_the_run_goes_on(make):
    _ask_once.asked = False
    h = await make(_ask_once)
    run_id = await create(h, "auto")
    await _published(h, run_id)
    assert "run.gate_opened" not in h.platform.types()
    meta, _ = _primary(h)
    (assumption,) = meta.metadata["assumptions"]
    assert assumption["question"] == "Which population?" and assumption["default"] == "A"
    (reply,) = _events(workspace(h, run_id), "researcher.response")
    assert reply["researcher"] == "system" and reply["option_text"] == "A"
    assert h.factory_roles["framing"] == 2  # asked, then framed again with the reply
    assert h.platform.of_type("experiment_design.assumption")


async def test_an_exhausted_allowance_ends_the_run_incomplete_not_stopped(make):
    h = await make(_final_check_always_has_a_major)
    run_id = await create(h, "auto", review_policy={"max_auto_revisions": 0})
    await _published(h, run_id)
    meta, content = _primary(h)
    assert meta.metadata["review_complete"] is False
    assert meta.metadata["gaps"]
    assert b"## Open findings" in content
    assert h.factory_roles["revision"] == 0


async def test_the_revision_loop_is_bounded_and_the_run_still_publishes(make):
    h = await make(_final_check_always_has_a_major)
    run_id = await create(h, "auto")
    await _published(h, run_id)
    steps = [e.step_key for e in h.platform.of_type("run.step_changed")]
    assert steps.count("verify") == 3  # the final check ran again after each of two revisions
    assert h.factory_roles["revision"] == 2
    meta, _ = _primary(h)
    assert meta.metadata["review_complete"] is False
    # each automatic revision publishes its diff and response between uploaded plans
    diffs, responses = _of_schema(h, REVISION_DIFF), _of_schema(h, REVISION_RESPONSE)
    assert len(diffs) == len(responses) == 2
    for (_, diff), (_, response) in zip(diffs, responses, strict=True):
        assert diff["artifact_before"] == response["artifact_before"]
        assert diff["artifact_after"] == response["artifact_after"]
        for key in ("artifact_before", "artifact_after"):
            assert h.platform.artifact(diff[key])[0].schema_id == EXPERIMENT_DESIGN_EXP_PLAN
        assert diff["artifact_before"] != diff["artifact_after"]
    assert len(h.platform.of_type("review.completed")) == 1  # the review ends the loop


def _of_schema(h, schema_id):
    return [
        (m, json.loads(c)) for m, c in h.platform.artifacts.values() if m.schema_id == schema_id
    ]


def _id_of(h, meta):
    return next(i for i, (m, _) in h.platform.artifacts.items() if m is meta)


def _final_check_fails(role, body):
    if role == "final_check":
        raise ConnectionError("reviewer endpoint down")
    return body


async def test_a_failing_reviewer_ends_the_run_with_a_review_gap_not_a_failure(make):
    h = await make(_final_check_fails)
    run_id = await create(h, "auto")
    await _published(h, run_id)
    meta, content = _primary(h)
    assert meta.metadata["review_complete"] is False
    assert any("Reviewer call failed" in gap for gap in meta.metadata["gaps"])
    assert b"## Open findings" in content
    stops = _events(workspace(h, run_id), "workflow.stop")
    assert stops and "Reviewer call failed" in stops[-1]["reason"]


async def test_a_run_killed_mid_step_resumes_and_reuses_the_finished_stages(make):
    hit, release = threading.Event(), threading.Event()
    calls = {"design": 0}

    def die_in_design(role, body):
        if role == "design":
            calls["design"] += 1
            if calls["design"] == 1:
                hit.set()
                release.wait(10)
                raise ConnectionError("process died")  # the first process never finishes it
        return body

    h = await make(die_in_design)
    run_id = await create(h, "auto")
    async with asyncio.timeout(30):
        while not hit.is_set():
            await asyncio.sleep(0.01)
    stage = workspace(h, run_id) / "stage-02"
    brief = (stage / "research_brief.md").read_bytes()  # understand finished before the kill
    release.set()
    await h.restart()
    state = await h.state(run_id)
    assert state["phase"] == "paused" and state["pause_reason"] == "interrupted"
    assert (await h.resume(run_id, keys())).status_code == 200
    await _published(h, run_id)
    assert (stage / "research_brief.md").read_bytes() == brief
    assert h.factory_roles["framing"] == 1  # understand was not run again
    assert h.platform.types()[-1] == "run.published"


async def test_the_critics_read_the_resource_register(make):
    h = await make()
    run_id = await create(h, "auto")
    await _published(h, run_id)
    read = {
        d["name"]
        for e in _events(workspace(h, run_id), "tool.result")
        if e["task"].split(":")[0] in {"methodologist", "skeptic"} and e["tool"] == "read"
        for d in ([e["result"]] if "name" in e["result"] else e["result"].get("documents", []))
    }
    assert "resources" in read


async def test_the_final_check_reads_the_plan_brief_and_resources_not_the_critics(make):
    h = await make()
    run_id = await create(h, "auto")
    await _published(h, run_id)
    read = {
        d["name"]
        for e in _events(workspace(h, run_id), "tool.result")
        if e["task"].startswith("final_check:") and e["tool"] == "read"
        for d in ([e["result"]] if "name" in e["result"] else e["result"].get("documents", []))
    }
    assert {"plan", "research_brief"} <= read
    assert not read & {
        "methodologist_review",
        "skeptic_review",
        "response",
        "plan_diff",
        "methodologist_rejoinder",
        "skeptic_rejoinder",
        "deterministic_findings",
    }
