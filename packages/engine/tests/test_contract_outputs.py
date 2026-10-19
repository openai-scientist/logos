"""Contract-owned schemas, review.completed and ctx.upload."""

import json

import pytest
from logos_contract import (
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
    Anchor,
    Finding,
    Phase,
    RevisionItem,
)

from logos_engine import EngineSpec, SpecError, Step, StepResult
from logos_engine.testing import EngineHarness, FakeLLMFactory

PLAN = "plan.md"
FINDINGS = "findings.json"


def _spec(draft_step, review_step, **kw):
    base = dict(
        engine_key="demo",
        version="1",
        steps=[
            Step("draft", "Draft", Phase.drafting, draft_step),
            Step("review", "Review", Phase.reviewing, review_step),
        ],
        primary_artifact=PLAN,
        output_schemas={PLAN: "demo.plan/v1", FINDINGS: REVIEW_FINDINGS},
    )
    return EngineSpec(**{**base, **kw})


def _noop(ctx):
    return StepResult()


@pytest.mark.parametrize("schema", [REVIEW_FINDINGS, REVISION_DIFF, REVISION_RESPONSE])
def test_contract_schemas_are_allowed_as_outputs(schema):
    _spec(_noop, _noop, output_schemas={PLAN: "demo.plan/v1", "x.json": schema})


def test_unknown_foreign_schema_is_still_rejected():
    with pytest.raises(SpecError):
        _spec(_noop, _noop, output_schemas={PLAN: "demo.plan/v1", "x.json": "other.x/v1"})


async def _harness(tmp_path, spec):
    harness = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({}))
    return await harness.start()


async def test_sync_step_uploads_findings_and_emits_review_completed(tmp_path):
    def draft(ctx):
        return StepResult(outputs={PLAN: "the plan"})

    def review(ctx):
        plan_id = ctx.upload_blocking("plan-draft.md", "demo.plan/v1", "the plan")
        again = ctx.upload_blocking("plan-draft.md", "demo.plan/v1", "the plan")
        assert again == plan_id  # idempotent
        findings = ctx.upload_blocking(
            FINDINGS, REVIEW_FINDINGS, {"reviewed_artifact_id": plan_id, "findings": []}
        )
        ctx.review_completed(1, True, findings)
        return StepResult(review_complete=True)

    h = await _harness(tmp_path, _spec(draft, review))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        by_schema = {m.schema_id: (i, c) for i, (m, c) in h.platform.artifacts.items()}
        findings_id, body = by_schema[REVIEW_FINDINGS]
        draft_id = next(
            i for i, (m, _) in h.platform.artifacts.items() if m.filename == "plan-draft.md"
        )
        assert f'"reviewed_artifact_id": "{draft_id}"'.encode() in body
        done = h.platform.of_type("review.completed")
        assert len(done) == 1
        assert done[0].payload == {
            "round": 1,
            "passed": True,
            "artifact_id": findings_id,
            "error": None,
        }
        assert h.platform.types().count("artifact.delivered") == len(h.platform.artifacts)
    finally:
        await h.stop()


async def test_async_step_can_upload(tmp_path):
    async def draft(ctx):
        artifact_id = await ctx.upload(FINDINGS, REVIEW_FINDINGS, {"findings": []})
        assert artifact_id
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(draft, _noop))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        assert any(m.schema_id == REVIEW_FINDINGS for m, _ in h.platform.artifacts.values())
    finally:
        await h.stop()


async def test_upload_with_a_foreign_schema_fails_the_run(tmp_path):
    def draft(ctx):
        ctx.upload_blocking("x.json", "other.x/v1", {})
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(draft, _noop))
    try:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "failed")
        assert state["failure"]["code"] == "ARTIFACT_SCHEMA_INVALID"
        assert not h.platform.artifacts
    finally:
        await h.stop()


async def test_emit_still_rejects_foreign_and_lifecycle_types(tmp_path):
    def draft(ctx):
        for bad in ("review.completed", "other.thing"):
            with pytest.raises(ValueError):
                ctx.emit(bad, {})
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(draft, _noop))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
    finally:
        await h.stop()


def _finding(finding_id="F1-1", severity="blocking", artifact_id=None):
    return Finding(
        finding_id=finding_id,
        anchor=Anchor(locator="document:plan", artifact_id=artifact_id),
        severity=severity,
        issue="the baseline is missing",
        author="reviewer",
    )


async def test_publish_review_uploads_draft_and_findings_and_anchors_them(tmp_path):
    async def review(ctx):
        findings_id = await ctx.publish_review(
            1, ("plan-draft.md", "demo.plan/v1", "the plan"), [_finding()], passed=False
        )
        assert findings_id
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(_noop, review))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        draft_id = next(
            i for i, (m, _) in h.platform.artifacts.items() if m.filename == "plan-draft.md"
        )
        findings_id, body = next(
            (i, c) for i, (m, c) in h.platform.artifacts.items() if m.schema_id == REVIEW_FINDINGS
        )
        report = json.loads(body)
        assert report["reviewed_artifact_id"] == draft_id and report["passed"] is False
        assert (
            report["reviewer_model"] and report["findings"][0]["anchor"]["artifact_id"] == draft_id
        )
        (done,) = h.platform.of_type("review.completed")
        assert done.payload == {
            "round": 1,
            "passed": False,
            "artifact_id": findings_id,
            "error": None,
        }
    finally:
        await h.stop()


async def test_publish_review_with_an_error_reports_it(tmp_path):
    def review(ctx):
        ctx.publish_review_blocking(
            1, ("plan-draft.md", "demo.plan/v1", "x"), [_finding()], False, "reviewer failed"
        )
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(_noop, review))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        (done,) = h.platform.of_type("review.completed")
        assert done.payload["error"] == "reviewer failed" and done.payload["passed"] is False
    finally:
        await h.stop()


async def test_publish_review_rejects_a_passed_flag_that_contradicts_the_findings(tmp_path):
    def review(ctx):
        ctx.publish_review_blocking(1, ("d.md", "demo.plan/v1", "x"), [_finding()], True)
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(_noop, review))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "failed")
    finally:
        await h.stop()


async def test_publish_revision_uploads_diff_and_response(tmp_path):
    async def review(ctx):
        before = await ctx.upload("plan-draft.md", "demo.plan/v1", "old")
        after = await ctx.upload("plan-draft.md", "demo.plan/v1", "new")
        await ctx.publish_revision(
            1, before, after, "-old\n+new\n", [RevisionItem(finding_id="F1-1", outcome="fixed")]
        )
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(_noop, review))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        by_schema = {
            m.schema_id: json.loads(c)
            for m, c in h.platform.artifacts.values()
            if m.schema_id in (REVISION_DIFF, REVISION_RESPONSE)
        }
        diff, answer = by_schema[REVISION_DIFF], by_schema[REVISION_RESPONSE]
        assert diff["patch"] == "-old\n+new\n" and diff["artifact_before"] != diff["artifact_after"]
        assert answer["items"] == [{"finding_id": "F1-1", "outcome": "fixed", "note": None}]
        assert answer["artifact_after"] == diff["artifact_after"]
    finally:
        await h.stop()
