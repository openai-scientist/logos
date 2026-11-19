"""The question to the researcher about who the question is about, and what is stored from the
answer. The tool ``ask_population`` asks it from the agent loop and the prelude asks it before any
map exists; both put the same question and store the same answer."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import Presence
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor
from logos_engine.harness.checkpoint import frame
from logos_engine.harness.permissions import policy_for

from logos_dataset import framing, population
from logos_dataset.checkpoints import CHECKPOINTS, HEADERS
from logos_dataset.workspace import question_rows

#: The name of the action the researcher is asked about.
ACTION = "dataset.ask_population"
HEADER = HEADERS[ACTION]
WHY = (
    "The result speaks for the people you choose. The run never waits for the answer: without "
    "one it takes the first option and says that you did not confirm it."
)
ABOUT_THEM = "The result speaks only for the rows with this label; every row stays in the table."
ABOUT_ALL = "No limit on who the result speaks for is recorded."


def _text(ws: Any, first: dict[str, Any]) -> str:
    """The question as the frame of a choice among options: the suggestion names the option code
    recommends and why, not an approval."""
    checkpoint = CHECKPOINTS[ACTION]
    asked = population.question_of(ws)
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


def options_of(offered: list[dict[str, Any]]) -> list[AskOption]:
    return [
        *(AskOption(id=o["id"], label=o["label"], description=ABOUT_THEM) for o in offered),
        AskOption(id=population.EVERYONE, label=population.EVERYONE_LABEL, description=ABOUT_ALL),
    ]


def ask_args(ws: Any, offered: list[dict[str, Any]]) -> tuple[Any, ...]:
    """What ``ask`` and ``ask_async`` take for the question, in order."""
    first = offered[0]
    return (
        _text(ws, first),
        framing.recommended_first(options_of(offered), first["id"]),
        first["id"],
        WHY,
    )


def chosen(
    ctx: RunContext, ws: Any, offered: list[dict[str, Any]], answer: Any | None
) -> dict[str, Any]:
    """The answer to store for ``offered``: the researcher's pick, or the first option by code when
    there is none (``answer`` None: the researcher is away). ``early`` marks an answer given before
    the map, which the map keeps while its choice is still offered."""
    options = options_of(offered)
    pick, by = offered[0]["id"], "code"
    if answer is None:
        ctx.assume(
            population.QUESTION,
            [o.label for o in options],
            options[0].label,
            "the researcher is away",
        )
    elif answer.by == "researcher" and answer.option_id in {o.id for o in options}:
        pick, by = answer.option_id, "researcher"
    elif answer.by == "researcher":  # a typed answer names no column: the first stands
        ctx.assume(
            population.QUESTION,
            [o.label for o in options],
            options[0].label,
            "the answer named none of the options",
        )
    picked = next((o for o in offered if o["id"] == pick), None)
    return {
        "offered": population.key_of(offered),
        "column": picked["column"] if picked else None,
        "levels": picked["levels"] if picked else None,
        "by": by,
        "early": not question_rows(ws),
    }


def ask_before_the_map(ctx: RunContext, ws: Any, offered: list[dict[str, Any]]) -> None:
    """Put the question to the researcher from a worker thread, before any map exists, and store the
    answer: the map takes it when it is stored. A run that stops while the question is open asks
    it again and gets the stored answer, never a second gate. A researcher who is away is not
    asked: the first option stands, by code."""
    away = policy_for(ctx.request).presence is Presence.away
    answer = None if away else ctx.ask(*ask_args(ws, offered), counted=False, header=HEADER)
    record = chosen(ctx, ws, offered, answer)
    ws.put(population.ANSWER, record, Actor.user if record["by"] == "researcher" else Actor.code)
