"""Contract-owned schemas, review.completed and ctx.upload."""

from logos_contract import (
    REVIEW_FINDINGS,
    Anchor,
    Finding,
    Phase,
)

from logos_engine import EngineSpec, Step, StepResult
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


def _finding(finding_id="F1-1", severity="blocking", artifact_id=None):
    return Finding(
        finding_id=finding_id,
        anchor=Anchor(locator="document:plan", artifact_id=artifact_id),
        severity=severity,
        issue="the baseline is missing",
        author="reviewer",
    )


async def test_publish_review_rejects_a_passed_flag_that_contradicts_the_findings(tmp_path):
    async def review(ctx):
        await ctx.publish_review(1, ("d.md", "demo.plan/v1", "x"), [_finding()], True)
        return StepResult(outputs={PLAN: "p"})

    h = await _harness(tmp_path, _spec(_noop, review))
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "failed")
    finally:
        await h.stop()
