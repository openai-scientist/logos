"""What several tools share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from logos_engine.answering import noted
from logos_engine.context import Answer, RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    Question,
    QuestionRefused,
    Workspace,
    ask_question,
    current_workspace,
)
from logos_engine.harness.questions import ask_or_decide, owed

from logos_experiment_design.workspace import hypotheses_of, hypothesis_of


def refuse(reason: str) -> dict[str, Any]:
    """The result of a tool call that changed nothing; the agent reads the reason and fixes it."""
    return {"error": reason}


def unknown_hypothesis(ws: Workspace, hid: str) -> str | None:
    if hypothesis_of(ws, hid) is None:
        known = ", ".join(h["id"] for h in hypotheses_of(ws))
        return f"{hid} is not a hypothesis of the set; the hypotheses are {known}"
    return None


def first(problems: list[str], shown: int = 4) -> str:
    more = f"; and {len(problems) - shown} more" if len(problems) > shown else ""
    return "; ".join(problems[:shown]) + more


def kept_by_the_tool(ws: Workspace, answer: Answer) -> None:
    """The tool that put the question reads the answer it gets back and writes it itself, with
    the rest of its result, so the question has no write of its own."""


def ask_researcher(
    ctx: RunContext,
    key: str,
    build: Callable[[Workspace], Ask | None],
    feeds: tuple[str, ...] = (),
    *,
    suggestion_last: bool = True,
    counted: bool = False,
) -> Answer:
    """Put a question of a tool to the researcher, in the tool's own call, and return the answer.

    With the setting ``question_checks`` the question goes through the harness: it is built and
    checked against the frame of a question first, it waits its turn at the gate, and the work
    that reads the objects it ``feeds`` waits while it is open. A question that breaks a rule is
    never asked: ``QuestionRefused`` says why, and the tool gives the reason back to the agent.
    A question code puts is never counted against the agent's own questions (the lock waits for
    it); ``counted`` marks a question in the agent's own words, which is.

    With the setting off the question is asked as it was before the frame existed: the options
    carry no description and, when ``suggestion_last`` is set, the suggestion stands last."""
    if getattr(ctx.settings, "question_checks", True):
        return noted(
            ask_question(
                ctx, Question(key, build, kept_by_the_tool, feeds=feeds, counted=counted)
            )
        )
    ask = build(current_workspace())
    if ask is None:
        raise QuestionRefused(key, ["what the question needs is not known yet"])
    options = [o.model_copy(update={"description": ""}) for o in ask.options]
    if suggestion_last:
        options.sort(key=lambda o: o.id == ask.recommended)
    return noted(
        ctx.ask(ask.text, options, ask.recommended, ask.why, counted=counted, sealed=ask.sealed)
    )


def decide_or_ask(
    ctx: RunContext,
    key: str,
    build: Callable[[Workspace], Ask | None],
    feeds: tuple[str, ...] = (),
    *,
    why: str,
    fact: tuple[str, str] | None = None,
) -> Answer:
    """``ask_researcher`` for a question that only a full co-working run asks. In a light run
    that asks only what is owed, the agent takes the recommended option: the decision, why and how
    to reverse it are logged and listed in the stage review, and the researcher is not asked.
    ``fact`` is the (kind, subject) the question asks, skipped when the ledger holds it."""
    if not owed(ctx):
        return ask_researcher(ctx, key, build, feeds)
    # the lock question lists what the agent decided, only in a run that decides
    current_workspace().put("light_decided", True, Actor.code)
    question = Question(key, build, kept_by_the_tool, feeds=feeds)
    return noted(ctx._blocking(ask_or_decide(ctx, question, why=why, fact=fact)))
