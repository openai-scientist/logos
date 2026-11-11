"""The question to the researcher about who the question is about. Code makes the call once a
question map is stored and a column lists a label that shares a word with the question; the answer
sets the population row of the map. The question never blocks: an away researcher and an auto run
take the first option and the map records that nobody confirmed it."""

from __future__ import annotations

import asyncio
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_engine import Tool
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.checkpoint import frame
from logos_engine.harness.permissions import policy_for
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import framing, population
from logos_dataset.checkpoints import CHECKPOINTS, HEADERS
from logos_dataset.tools.question import record_population
from logos_dataset.workspace import question_rows

ASK_POPULATION = ActionType(name="dataset.ask_population", group=ActionGroup.read_compute)
_WHY = (
    "The result speaks for the people you choose. The run never waits for the answer: without "
    "one it takes the first option and says that you did not confirm it."
)


HEADER = HEADERS["dataset.ask_population"]
_ABOUT_THEM = "The result speaks only for the rows with this label; every row stays in the table."
_ABOUT_ALL = "No limit on who the result speaks for is recorded."


_SUMMARY = (
    "Ask the researcher who the question is about, among the columns that list a label of the "
    "question. Code calls it; you do not."
)
_EXAMPLE = "ask_population()"


class AskPopulationArgs(BaseModel):
    """Code makes the call: it takes no argument."""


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


def _text(ws: Any, first: dict[str, Any]) -> str:
    """The question as the frame of a choice among options: the suggestion names the option code
    recommends and why, not an approval."""
    checkpoint = CHECKPOINTS[ASK_POPULATION.name]
    asked = question_rows(ws)[0]["question"]
    text = frame(
        checkpoint.decides,
        f"{population.QUESTION} Your question: {asked} Each option is a label of a column of one "
        "answer per row that shares a word with it. The table keeps every row whatever you "
        "choose.",
        f"{first['label']}: of the labels that share a word with your question, it holds the most "
        f"rows. {checkpoint.if_approved} Choose {population.EVERYONE_LABEL} when your question is "
        "about every row: then no limit on who the result speaks for is recorded.",
        checkpoint.otherwise,
        checkpoint.why,
    )
    return f"{text}\nRisk: {checkpoint.risk}"


async def _ask_population(ctx: RunContext, args: AskPopulationArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(RULES, ws):
        return observation(found)
    offered = population.pending(ws)
    assert offered is not None
    options = [
        *(AskOption(id=o["id"], label=o["label"], description=_ABOUT_THEM) for o in offered),
        AskOption(id=population.EVERYONE, label=population.EVERYONE_LABEL, description=_ABOUT_ALL),
    ]
    first = offered[0]
    chosen, by = first["id"], "code"
    if policy_for(ctx.request).presence is Presence.away:
        ctx.assume(
            population.QUESTION,
            [o.label for o in options],
            options[0].label,
            "the researcher is away",
        )
    else:
        answer = await ctx.ask_async(
            _text(ws, first),
            framing.recommended_first(options, first["id"]),
            first["id"],
            _WHY,
            counted=False,
            header=HEADER,
        )
        if answer.by == "researcher" and answer.option_id in {o.id for o in options}:
            chosen, by = answer.option_id, "researcher"
        elif answer.by == "researcher":  # a typed answer names no column: the first stands
            ctx.assume(
                population.QUESTION,
                [o.label for o in options],
                options[0].label,
                "the answer named none of the options",
            )
    picked = next((o for o in offered if o["id"] == chosen), None)
    # recording runs table jobs that wait on the run's event loop, so it leaves the loop's thread
    await asyncio.to_thread(
        record_population,
        ctx,
        ws,
        {
            "offered": population.key_of(offered),
            "column": picked["column"] if picked else None,
            "levels": picked["levels"] if picked else None,
            "by": by,
        },
    )
    return accepted(
        column=picked["column"] if picked else None,
        levels=picked["levels"] if picked else None,
        confirmed=by == "researcher",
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
