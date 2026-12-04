from typing import Any

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.context import Answer, AskOption
from logos_engine.harness import ActionPipeline, Workspace
from logos_engine.testing.gate import answered


class FakeCtx:
    """The part of a run context the harness uses: writes, emits and a scripted researcher."""

    engine_key = "toy"
    language = "en"

    def __init__(self, replies: list[str] | None = None):
        self.writes: dict[str, Any] = {}
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.asked: list[str] = []
        self.replies = list(replies or [])
        self.texts: list[str] = []  # what the researcher types with each reply, in order
        self.by = "researcher"  # who the answers come from

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value

    def emit(
        self,
        activity_type: str,
        payload: dict[str, Any],
        summary: str | None = None,
        *,
        check: bool = True,
    ) -> None:
        assert activity_type.startswith(self.engine_key + ".")
        self.emitted.append((activity_type, payload))

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
        action: str = "",
    ) -> Answer:
        self.asked.append(question)
        option_id = self.replies.pop(0) if self.replies else recommended
        text = self.texts.pop(0) if self.texts else ""
        return answered(self, option_id=option_id, label=option_id, text=text, by=self.by)


@pytest.fixture
def ctx() -> FakeCtx:
    return FakeCtx()


@pytest.fixture
def ws(ctx: FakeCtx) -> Workspace:
    return Workspace(ctx)  # type: ignore[arg-type]


def _refuse_rows(action, args):
    return "rows never leave" if args.get("rows") else None


def build_pipeline(
    ctx: FakeCtx, ws: Workspace, preset: Preset, presence: Presence
) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": preset}, presence=presence)
    return ActionPipeline(ctx, ws, policy, "toy", [_refuse_rows], lambda: None)  # type: ignore[arg-type]


@pytest.fixture
def pipeline(ctx, ws):
    return build_pipeline(ctx, ws, Preset.co_work, Presence.present)


@pytest.fixture
def pipeline_away(ctx, ws):
    return build_pipeline(ctx, ws, Preset.milestones, Presence.away)
