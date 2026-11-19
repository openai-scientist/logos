"""A tool call whose argument is refused never runs the tool."""

from logos_contract.actions import PermissionPolicy, Presence, Preset
from pydantic import BaseModel

from logos_engine import Tool
from logos_engine.harness import (
    ActionPipeline,
    HarnessTool,
    Workspace,
    bound_workspace,
)
from logos_engine.harness.loop import _wrapped

from .toy_engine import (
    GOOD_REPLIES,
    SET_GREETING,
    ToyCtx,
)

COLUMNS = {
    "type": "object",
    "properties": {
        "column": {"type": "string", "enum": ["salary", "hours", "country"]},
        "others": {"type": "array", "items": {"type": "string", "enum": ["salary", "hours"]}},
    },
}


class ColumnArgs(BaseModel):
    column: str


def _pipeline(ctx, ws):
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None)


async def test_a_refused_argument_never_runs_the_tool_nor_reaches_the_pipeline():
    ctx = ToyCtx(GOOD_REPLIES)
    ws = Workspace(ctx)
    pipeline = _pipeline(ctx, ws)
    ran: list[str] = []
    tool = Tool("pick", "Pick a column.", ColumnArgs, lambda c, a: ran.append(a["column"]) or {})
    wrapped = _wrapped(
        HarnessTool(tool, SET_GREETING.name, schema=lambda w: COLUMNS), SET_GREETING, pipeline
    )
    with bound_workspace(ws):
        answer = await wrapped.run(ctx, {"column": "salry"})
    assert "Closest: salary" in answer["error"]
    assert ran == [] and pipeline.entries() == []
