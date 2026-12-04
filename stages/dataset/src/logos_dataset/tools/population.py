"""The question to the researcher about who the question is about. The prelude asks it as soon as
a column lists a label that shares a word with the question, before any map exists; the agent
calls the tool for an offer that only the map brings. The answer sets the population row of the
map once there is one. The question never blocks: an away
researcher and an auto run take the first option and the map records that nobody confirmed it."""

from __future__ import annotations

import asyncio
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.permissions import policy_for
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import population
from logos_dataset.checkpoints import CHECKPOINTS
from logos_dataset.population_ask import ABOUT_ALL as _ABOUT_ALL  # noqa: F401
from logos_dataset.population_ask import ABOUT_THEM as _ABOUT_THEM  # noqa: F401
from logos_dataset.population_ask import ACTION, ask_args, chosen
from logos_dataset.tools.question import record_population

ASK_POPULATION = ActionType(name=ACTION, group=ActionGroup.read_compute)

_SUMMARY = (
    "Ask the researcher who the question is about, among the columns that list a label of the "
    "question, when the researcher has not been asked about it yet."
)
_EXAMPLE = "ask_population()"


class AskPopulationArgs(BaseModel):
    """The call takes no argument."""


def _is_offered(ws: Workspace) -> str | None:
    if population.pending(ws) is not None:
        return None
    return "no column lists a label of the question that you have not been asked about"


RULES = (
    ToolRule(
        "A column lists a label that shares a word with the question, and the researcher was not "
        "asked about it yet.",
        _is_offered,
        "ask nothing: the population stays as it is",
    ),
)


async def _ask_population(ctx: RunContext, args: AskPopulationArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(RULES, ws):
        return observation(found)
    offered = population.pending(ws)
    assert offered is not None
    answer = None
    if policy_for(ctx.request).presence is not Presence.away:
        answer = await ctx.ask_async(
            *ask_args(ws, offered, ctx.language),
            counted=False,
            header=CHECKPOINTS[ACTION].in_language(ctx.language).header,
            action=ACTION,
        )
    record = chosen(ctx, ws, offered, answer)
    # recording runs table jobs that wait on the run's event loop, so it leaves the loop's thread
    await asyncio.to_thread(record_population, ctx, ws, record)
    return accepted(
        column=record["column"], levels=record["levels"], confirmed=record["by"] == "researcher"
    )


def population_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "ask_population",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                AskPopulationArgs,
                _ask_population,
                mutates=True,
            ),
            ASK_POPULATION.name,
        )
    ]
