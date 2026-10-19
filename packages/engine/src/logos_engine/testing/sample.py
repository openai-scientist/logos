"""A small engine used by the tests of the skeleton and as a template for a port.

collect -> write -> review, with a back edge review -> write (one pass), an artifact_review gate
after ``write`` in light, and one assumption in ``collect`` (recorded only). ``write`` is async,
the others are sync.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field

from logos_contract import GateAnswer, GateKind, GateSelection, InteractionMode, Phase
from pydantic import BaseModel, Field

from ..context import RunContext
from ..spec import EngineSpec, GateSpec, Step, StepResult

ENGINE_KEY = "sample"
REPORT = "report.md"
NOTES = "notes.json"


class SampleSettings(BaseModel):
    tone: str = "plain"
    max_words: int = Field(100, gt=0)


@dataclass
class SampleHooks:
    """Lets a test see which steps ran and hold ``write`` until released."""

    calls: Counter = field(default_factory=Counter)
    block: asyncio.Event | None = None
    settings: list = field(default_factory=list)  # ctx.settings seen by `collect` and `review`


def sample_spec(hooks: SampleHooks | None = None) -> EngineSpec:
    hooks = hooks or SampleHooks()

    def collect(ctx: RunContext) -> StepResult:
        hooks.calls["collect"] += 1
        hooks.settings.append(ctx.settings)
        question = "Which scope should the report cover?"
        scope = ctx.assume(question, ["narrow", "broad"], "narrow", "the request does not say")
        brief = ctx.input("sample.brief/v1")
        text = brief.path.read_text("utf-8") if brief else ""
        return StepResult(outputs={NOTES: {"scope": scope, "brief": text}})

    async def write(ctx: RunContext) -> StepResult:
        hooks.calls["write"] += 1
        notes = ctx.read_json("collect", NOTES)
        if hooks.block is not None:
            await hooks.block.wait()
        ctx.checkpoint()
        fixes = ""
        if ctx.exists("review", "review.json"):
            fixes = " fixes: " + ctx.read_json("review", "review.json")["verdict"]
        draft = ctx.llm("stage").complete(f"write the {notes['scope']} report{fixes}")
        return StepResult(outputs={REPORT: f"{draft} [{notes['scope']}]"})

    def review(ctx: RunContext) -> StepResult:
        hooks.calls["review"] += 1
        hooks.settings.append(ctx.settings)
        report = ctx.read_text("write", REPORT)
        verdict = ctx.llm("review").complete(f"review: {report}")
        outputs = {"review.json": {"verdict": verdict}}
        if verdict.startswith("PASS"):
            return StepResult(outputs=outputs, review_complete=True)
        return StepResult(outputs=outputs, next="write", review_complete=False)

    def report_payload(ctx: RunContext):
        return "Is the report good enough?", [REPORT]

    def report_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
        return "write" if answer.action == "comment" else None

    def report_selection(ctx: RunContext) -> GateSelection:
        return GateSelection(
            key="section_ids",
            noun_singular="section",
            noun_plural="sections",
            valid_ids=["intro", "results"],
        )

    def final_selection(ctx: RunContext) -> GateSelection:
        return GateSelection(
            key="section_ids",
            noun_singular="section",
            noun_plural="sections",
            valid_ids=["final"],
        )

    return EngineSpec(
        engine_key=ENGINE_KEY,
        version="0.1.0",
        steps=[
            Step("collect", "Collect", Phase.drafting, collect),
            Step("write", "Write", Phase.drafting, write),
            Step("review", "Review", Phase.reviewing, review),
        ],
        edges={"review": ["write"], "write": ["write"]},
        max_loops={("review", "write"): 1, ("write", "write"): 1},
        gates=[
            GateSpec(
                key="report_review",
                kind=GateKind.artifact_review,
                after_step="write",
                modes=frozenset({InteractionMode.light}),
                payload=report_payload,
                apply=report_apply,
                selection=report_selection,
            )
        ],
        primary_artifact=REPORT,
        output_schemas={REPORT: "sample.report/v1", NOTES: "sample.notes/v1"},
        input_schemas=["sample.brief/v1"],
        activity_types=["sample.assumption", "sample.step_retry"],
        auto_revision=True,
        settings_model=SampleSettings,
        final_selection=final_selection,
    )
