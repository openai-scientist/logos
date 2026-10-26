"""A stage declared as a ``HarnessSpec`` runs as an ordinary ``EngineSpec``: a ``work`` step that
repairs the contract and a ``review`` step that reviews the result and writes the hand-off."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass

from logos_contract import Phase
from logos_contract.actions import CATALOGUE, ActionType
from logos_contract.base import ContractModel
from pydantic import BaseModel, Field, create_model

from ..context import RunContext
from ..spec import EngineSpec, SpecError, Step, StepResult
from .actions import ActionPipeline, Guard, Outcome
from .contract import Actor, ContractItem, ItemState, ItemStatus, Workspace
from .loop import HarnessTool, refresh, work
from .permissions import policy_for
from .review import HarnessFinding, Reviewer, review_loop

WORK = "work"
REVIEW = "review"


class HarnessSettings(BaseModel):
    """Settings every harness engine has, merged into the engine's own settings model."""

    #: The share of the stage token budget one contract item may spend before it goes to the
    #: researcher.
    item_budget_share: float = Field(0.2, gt=0, le=1)
    #: The most rounds of the independent review.
    review_max_rounds: int = Field(2, ge=1)


@dataclass(frozen=True)
class HarnessSpec:
    engine_key: str
    version: str
    contract: Sequence[ContractItem]
    prelude: Sequence[Callable[[RunContext, Workspace], None]]
    tools: Sequence[HarnessTool]
    actions: Mapping[str, ActionType]
    guards: Sequence[Guard]
    reviewers: Sequence[Reviewer]
    system_prompt: str
    handoff: tuple[str, str]  # artifact name, schema id
    build_handoff: Callable[[Workspace], ContractModel]
    input_schemas: Sequence[str] = ()
    settings_model: type[BaseModel] | None = None
    #: The workspace object the reviewers judge, and how a blocking finding is repaired (it
    #: returns the fields it changed). Both are needed when ``reviewers`` is not empty.
    review_object: str = ""
    fix: Callable[[RunContext, Workspace, list[HarnessFinding]], Awaitable[set[str]]] | None = None


@dataclass
class _RunState:
    ws: Workspace
    pipeline: ActionPipeline
    status: dict[str, ItemStatus]


def _check(h: HarnessSpec) -> None:
    prefix = h.engine_key + "."
    for name, action in h.actions.items():
        if not name.startswith(prefix) or not action.name.startswith(prefix):
            raise SpecError(f"engine action {name!r} must start with {prefix!r}")
    for ht in h.tools:
        if ht.action not in h.actions and ht.action not in CATALOGUE:
            raise SpecError(
                f"tool {ht.tool.name!r} uses action {ht.action!r}, which the engine does not "
                "declare and the catalogue does not list"
            )
    if h.reviewers and (not h.review_object or h.fix is None):
        raise SpecError("reviewers need review_object and fix")


def _gaps(state: _RunState) -> list[str]:
    gaps = [
        f"{s.key}: {s.reason}"
        for s in state.status.values()
        if s.state in (ItemState.red, ItemState.needs_you)
    ]
    gaps += [
        f"ready_to_{entry.action.partition('.')[2]}"
        for entry in state.pipeline.entries()
        if entry.outcome is Outcome.queued
    ]
    return list(dict.fromkeys(gaps))


def _settings_model(h: HarnessSpec) -> type[BaseModel]:
    if h.settings_model is None:
        return HarnessSettings
    return create_model(  # type: ignore[call-overload]
        f"{h.settings_model.__name__}WithHarness", __base__=(h.settings_model, HarnessSettings)
    )


def to_engine_spec(h: HarnessSpec) -> EngineSpec:
    _check(h)
    states: dict[str, _RunState] = {}

    async def do_work(ctx: RunContext) -> _RunState:
        ws = Workspace(ctx)
        # work() re-checks the contract after every repair, so the pipeline needs no callback.
        pipeline = ActionPipeline(
            ctx, ws, policy_for(ctx.request), h.engine_key, h.guards, lambda: None
        )
        return _RunState(ws, pipeline, await work(ctx, h, ws, pipeline))

    async def run_work(ctx: RunContext) -> StepResult:
        states[ctx.run_id] = await do_work(ctx)
        return StepResult()

    async def run_review(ctx: RunContext) -> StepResult:
        # A restarted process skipped the finished work step and lost its workspace: redo it.
        state = states.pop(ctx.run_id, None) or await do_work(ctx)
        if h.reviewers:
            assert h.fix is not None  # checked by _check
            fix = h.fix

            async def repair(findings: list[HarnessFinding]) -> set[str]:
                return await fix(ctx, state.ws, findings)

            outcome = await review_loop(
                ctx,
                h.review_object,
                state.ws,
                h.reviewers,
                repair,
                ctx.settings.review_max_rounds,
            )
            state.ws.put(
                "review",
                {
                    "rounds": outcome.rounds,
                    "findings": [f.model_dump(mode="json") for f in outcome.findings],
                    "known_risks": [f.model_dump(mode="json") for f in outcome.known_risks],
                },
                Actor.code,
            )
            state.status = refresh(ctx, h, state.ws, state.status)
        name, _ = h.handoff
        ctx.write(name, h.build_handoff(state.ws).model_dump(mode="json"))
        return StepResult(gaps=_gaps(state))

    key = h.engine_key
    return EngineSpec(
        engine_key=key,
        version=h.version,
        steps=[
            Step(WORK, "Repair the contract items", Phase.drafting, run_work),
            Step(REVIEW, "Review and hand off", Phase.reviewing, run_review),
        ],
        primary_artifact=h.handoff[0],
        output_schemas={h.handoff[0]: h.handoff[1]},
        input_schemas=h.input_schemas,
        activity_types=[f"{key}.item", f"{key}.action", f"{key}.inbox_item", f"{key}.review"],
        settings_model=_settings_model(h),
    )
