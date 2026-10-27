"""Extension check: a new engine built only from the public API, no core edit.

This file is the worked example of "Extending Logos" in docs/architecture.md.
It imports `logos_engine`, `logos_engine.testing` and `logos_contract` only, like a real
stage would. The Platform side of the same check is
services/management/tests/integration/research/test_extension_stage.py.
"""

from dataclasses import replace

import pytest
from logos_contract import (
    Anchor,
    Finding,
    GateAnswer,
    GateKind,
    GateSelection,
    InteractionMode,
    Phase,
    Severity,
)
from pydantic import BaseModel, Field

from logos_engine import EngineSpec, GateSpec, RunContext, SpecError, Step, StepResult
from logos_engine.runtime.app import capabilities_of
from logos_engine.testing import EngineHarness, FakeLLMFactory

ENGINE_KEY = "extension_demo"
DRAFT = "draft.md"
REVIEW_NOTES = "review_notes.json"


class DemoSettings(BaseModel):
    """The admin-tunable settings. Every field needs a default."""

    review_prefix: str = "REVIEW"
    max_points: int = Field(2, gt=0)


def demo_spec() -> EngineSpec:
    def draft(ctx: RunContext) -> StepResult:  # a sync step
        text = ctx.llm("stage").complete(f"draft at most {ctx.settings.max_points} points")
        return StepResult(outputs={DRAFT: text})

    async def review(ctx: RunContext) -> StepResult:  # an async step
        text = ctx.read_text("draft", DRAFT)
        verdict = ctx.llm("review").complete(f"{ctx.settings.review_prefix}: {text}")
        finding = Finding(
            finding_id="f1",
            anchor=Anchor(locator="point-1"),
            severity=Severity.minor,
            issue=verdict,
            author="reviewer",
        )
        await ctx.publish_review(1, (DRAFT, f"{ENGINE_KEY}.draft/v1", text), [finding], passed=True)
        return StepResult(outputs={REVIEW_NOTES: {"verdict": verdict}}, review_complete=True)

    def payload(ctx: RunContext):
        return "Is the draft good enough?", [DRAFT]

    def apply(ctx: RunContext, answer: GateAnswer) -> str | None:
        return "draft" if answer.action == "comment" else None

    def selection(ctx: RunContext) -> GateSelection:
        return GateSelection(
            key="point_ids", noun_singular="point", noun_plural="points", valid_ids=["p1", "p2"]
        )

    return EngineSpec(
        engine_key=ENGINE_KEY,
        version="0.1.0",
        steps=[
            Step("draft", "Draft", Phase.drafting, draft),
            Step("review", "Review", Phase.reviewing, review),
        ],
        edges={"review": ["draft"]},
        max_loops={("review", "draft"): 1},
        gates=[
            GateSpec(
                key="draft_review",
                kind=GateKind.artifact_review,
                after_step="review",
                modes=frozenset({InteractionMode.light}),
                payload=payload,
                apply=apply,
                selection=selection,
            )
        ],
        primary_artifact=DRAFT,
        output_schemas={DRAFT: f"{ENGINE_KEY}.draft/v1", REVIEW_NOTES: f"{ENGINE_KEY}.notes/v1"},
        settings_model=DemoSettings,
    )


@pytest.fixture
async def harness(tmp_path):
    h = EngineHarness(
        demo_spec(),
        tmp_path / "runs",
        client_factory=FakeLLMFactory({"stage": ["a draft"], "review": ["looks fine"]}),
    )
    await h.start()
    yield h
    await h.stop()


async def _published(h, run_id):
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


async def test_auto_runs_both_steps_and_publishes_the_primary(harness):
    run_id = await harness.create("auto")
    await _published(harness, run_id)
    types = harness.platform.types()
    assert "run.gate_opened" not in types and "review.completed" in types
    primary = [(m, c) for m, c in harness.platform.artifacts.values() if m.primary]
    assert len(primary) == 1
    assert primary[0][0].schema_id == f"{ENGINE_KEY}.draft/v1" and primary[0][1] == b"a draft"
    assert "review.findings/v1" in {m.schema_id for m, _ in harness.platform.artifacts.values()}


async def test_light_opens_the_gate_with_its_selection_and_approve_publishes(harness):
    run_id = await harness.create("light")
    gate = (await harness.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    assert gate["kind"] == "artifact_review" and gate["step_key"] == "review"
    assert gate["selection"]["valid_ids"] == ["p1", "p2"]
    assert (await harness.answer(run_id, gate["gate_id"])).status_code == 200
    await _published(harness, run_id)
    assert harness.platform.types().count("run.gate_opened") == 1


async def test_settings_default_reaches_the_step_and_the_override_changes_it(tmp_path):
    for values, expected in (({}, "REVIEW:"), ({"review_prefix": "CHECK"}, "CHECK:")):
        factory = FakeLLMFactory({"review": ["ok"]})
        async with EngineHarness(
            demo_spec(), tmp_path / expected.rstrip(":"), client_factory=factory, settings=values
        ) as h:
            run_id = await h.create("auto")
            await _published(h, run_id)
        assert any(p.startswith(expected) for role, p in factory.calls if role == "review")
        assert factory.settings[0].max_points == 2


def test_capabilities_list_schema_steps_and_settings_schema():
    caps = capabilities_of(demo_spec())
    assert caps.engine_key == ENGINE_KEY
    assert [s.step_key for s in caps.steps] == ["draft", "review"]
    assert {o.schema_id for o in caps.output_schemas} == {
        f"{ENGINE_KEY}.draft/v1",
        f"{ENGINE_KEY}.notes/v1",
    }
    assert caps.settings_schema["properties"]["max_points"]["default"] == 2


def test_a_schema_outside_the_engine_prefix_is_refused():
    with pytest.raises(SpecError):
        replace(demo_spec(), output_schemas={DRAFT: "somebody_else.draft/v1"})
