"""The link between the researcher's question and the columns, drafted before the agent starts.
One model call (no agent) reads the question and the dictionary and writes the requirements of the
question; code refuses a draft that breaks the rules of ``map_question``, so every column is a real
column and every level a label of the file. The valid draft is stored; the loop then makes the
call ``map_question`` with it, and the researcher is asked who the question is about and which
column is the outcome at once, ahead of the long repair tasks of the dictionary and the recipe.
A run that looks for its own question in the data has none to map and is left to the agent."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from logos_contract.disclosure import zero_count_shown
from logos_contract.handoff import QuestionReading
from logos_engine import Finish, RunContext
from logos_engine.framing import frame, nonce_for
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.calls import CallSpec, call_blocking
from logos_engine.harness.derive import Derive
from logos_engine.harness.loop import SETTLE_NOTE_MS
from logos_engine.harness.tool_rules import ToolRule, violations
from pydantic import BaseModel, Field, ValidationError

from logos_dataset import confirmations, derived, kinds, screen, zero_counts
from logos_dataset.ask import REPAIRS, SUBMIT, drop_empty, prompt_json, repair_problems
from logos_dataset.card import listed_levels
from logos_dataset.case import earlier_outcome_of
from logos_dataset.items import MAP_DRAFT, dictionary_call
from logos_dataset.prompts import load, render
from logos_dataset.tools.question import MapArgs, Requirement, _map_refusal
from logos_dataset.workspace import (
    dictionary_of,
    is_exploring,
    limits_of,
    put,
    question_rows,
    zero_counts_of,
)


class MapAnswer(BaseModel):
    requirements: list[Requirement] = Field(min_length=1)
    reading: QuestionReading | None = None


def objective_of(ws: Workspace) -> str | None:
    """The question of the researcher, as the run was given it."""
    text = str((ws.get("intent") or {}).get("objective") or "").strip()
    return text if len(text) >= 12 else None


def due(ctx: RunContext, ws: Workspace) -> bool:
    """Whether the draft is made now: the run has its own question, every column has been
    described, nothing is mapped and no draft was tried."""
    return (
        bool(getattr(ctx.settings, "draft_map", False))
        and not is_exploring(ws)
        and objective_of(ws) is not None
        and ws.get(MAP_DRAFT) is None
        and not question_rows(ws)
        and bool(dictionary_of(ws))
        and dictionary_call(ws) is None
    )


def _zeros(ws: Workspace, column: str, min_cell: int) -> dict[str, Any] | None:
    """The 0s of a numeric column as the card shows them: counted in the exploration rows, with the
    filled cells of those rows, or nothing when the count would name few rows."""
    counted = zero_counts_of(ws).get(column) or {}
    shown = zero_count_shown(counted.get("n_zero"), counted.get("n_of"), min_cell)
    if shown is None:
        return None
    return {"cells_equal_to_0": shown, "of_filled_cells": counted["n_of"], "in": "exploration rows"}


def _columns(ws: Workspace) -> list[dict[str, Any]]:
    listed = {v["name"]: listed_levels(v) for v in derived.cleaned_card(ws).get("variables", [])}
    min_cell = limits_of(ws).min_cell
    return [
        drop_empty(
            {
                "name": r["column"],
                "label": r.get("label"),
                "meaning": r.get("meaning"),
                "type": r.get("type"),
                "levels": listed.get(r["column"]),
                "zeros": _zeros(ws, r["column"], min_cell),
            }
        )
        for r in dictionary_of(ws)
    ]


@dataclass(frozen=True)
class Draft:
    """What the rules check: the run, the question and the draft a model sent."""

    ws: Workspace
    question: str
    args: Any


def _answer(draft: Draft) -> MapAnswer | None:
    try:
        return MapAnswer.model_validate(draft.args)
    except ValidationError:
        return None


def _shape(draft: Draft) -> str | None:
    try:
        answer = MapAnswer.model_validate(draft.args)
        MapArgs(
            question=(answer.reading.question if answer.reading else "") or draft.question,
            requirements=answer.requirements,
        )
    except ValidationError as error:
        return "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()[:5]
        )
    return None


def _kinds(draft: Draft) -> str | None:
    answer = _answer(draft)
    if answer is None:
        return None
    kinds = {r.kind for r in answer.requirements}
    missing = [k for k in ("exposure", "outcome") if k not in kinds]
    return "; ".join(f"the map has no {k} requirement" for k in missing) or None


def _columns_and_levels(draft: Draft) -> str | None:
    answer = _answer(draft)
    if answer is None:
        return None
    return _map_refusal(
        draft.ws,
        MapArgs(
            question=(answer.reading.question if answer.reading else "") or draft.question,
            requirements=answer.requirements,
        ),
    )


#: The hard rules of the draft: the prompt prints them and the same list checks the answer.
RULES = (
    ToolRule(
        "Send the requirements as a list, each with a label, a kind, columns, a coverage, levels "
        "and a note.",
        _shape,
        "send each requirement with the fields named",
    ),
    ToolRule(
        "Give the map at least one exposure and one outcome requirement.",
        _kinds,
        "add the missing requirement",
    ),
    ToolRule(
        "Use only the columns of the list, written exactly; a gap names no column; the levels of a "
        "population or an exposure are labels of its column as the list shows them.",
        _columns_and_levels,
        "name real columns and write the levels as the list shows them",
    ),
)

CALL = CallSpec(
    "draft_map",
    RULES,
    "no draft is stored and the agent writes the map",
    timeout_s=90,
)


def problems(ws: Workspace, question: str, args: Any) -> list[str]:
    """What is wrong with a draft ``args``: empty when ``map_question`` would take it. A draft
    that has the wrong shape is judged by that alone."""
    draft = Draft(ws, question, args)
    if shape := violations(RULES[:1], draft):
        return [p for _, p in shape]
    return [p for _, p in violations(RULES[1:], draft)]


def _check(ws: Workspace, question: str, repair: str):
    def validate(args: dict[str, Any], trace: Any) -> tuple[MapAnswer | None, list[str]]:
        if found := problems(ws, question, args):
            return None, repair_problems(repair, found)
        return MapAnswer.model_validate(args), []

    return validate


def draft(ctx: RunContext, ws: Workspace) -> None:
    """Draft the map when it is due and store it, or store that no draft could be made, so a later
    look does not try again. The agent maps the question itself when there is no draft."""
    if not due(ctx, ws):
        return
    question = objective_of(ws) or ""
    zero_counts.refresh(ctx, ws)
    template = load("map")
    nonce = nonce_for(ctx, "draft-map")
    task = render(
        template["user"], question=question, columns=frame(prompt_json(_columns(ws)), nonce)
    )
    earlier = earlier_outcome_of(ws)
    if earlier and earlier["column"] in {r["column"] for r in dictionary_of(ws)}:
        task += (
            "\n\nThe researcher approved this column as the outcome of this same question on "
            f"this file {earlier['where']}; map it as the outcome:\n"
            + frame(prompt_json([earlier["column"]]), nonce)
        )
    result = call_blocking(
        ctx,
        CALL,
        role="stage",
        system=template["system"],
        task=task,
        finish=Finish(
            MapAnswer,
            lambda output, trace: [],
            validate=_check(ws, question, template["repair"]),
        ),
        repairs=REPAIRS,
        finish_name=SUBMIT,
    )
    answer = None if result is None else result.output
    stored = answer.model_dump(mode="json", exclude_none=True) if answer else {"requirements": None}
    put(ws, MAP_DRAFT, stored, Actor.code)


def before_item(ctx: RunContext, ws: Workspace, keys: Sequence[str]) -> None:
    """Write the draft of the map when the item of the question map is about to be repaired and the
    draft is due: whoever repairs it, by code or by an agent, then starts from the draft."""
    if "question_map" in keys:
        draft(ctx, ws)


def settle(ctx: RunContext, ws: Workspace) -> dict[str, int]:
    """The work that needs a context between two tools, none of it a model call: the recipe steps
    of the kinds code checked (a column that became an exposure or an outcome keeps its values)
    and the confirmations. Returns the milliseconds of each part that
    took noticeable time."""
    ran: dict[str, int] = {}
    for name, part in (
        ("kinds", kinds.settle),
        ("confirmations", confirmations.settle),
    ):
        started = time.monotonic()
        part(ctx, ws)
        ms = round((time.monotonic() - started) * 1000)
        if ms >= SETTLE_NOTE_MS:
            ran[name] = ms
    return ran


def _screen(ctx: RunContext, ws: Workspace) -> None:
    """Record the screening of the prelude and do the one a change of the question, the outcome or
    the recipe left due. While the first description of the columns is still to come nothing is
    recorded, so the description and the screening never write the data card together; the
    screening of the prelude computes beside the description and the description writes the
    dictionary, which makes this derived object due again.

    The rules between the columns of the question come first: a tool that changed the question or
    the outcome left them to this object while the stage computes in the background, and the
    screening reads the checks they add. A search for the same inputs asks the table nothing."""
    if dictionary_call(ws) is not None:
        return  # the description of the columns is to come and writes the card: it makes this due
    derived.refresh_cross_rules(ctx, ws)
    screen.settle(ctx, ws)


#: The screening: it reads every object its inputs come from (the table the recipe leaves, the
#: question map, the outcome, the checks, the split) and writes its findings itself.
SCREENING = Derive(
    screen.DERIVED,
    (
        "sources",
        "columns",
        "identifiers",
        "data_card",
        "dictionary",
        "question_map",
        "outcome",
        "data_checks",
        "cleaning_recipe",
        "split",
        # its measurement groups say which columns come before an outcome in the same measure
        "source_attributes",
    ),
    _screen,
)
