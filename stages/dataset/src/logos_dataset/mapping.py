"""The link between the researcher's question and the columns, drafted before the agent starts.
One model call (no agent) reads the question and the dictionary and writes the requirements of the
question; code refuses a draft that breaks the rules of ``map_question``, so every column is a real
column and every level a label of the file. The valid draft is stored; the loop then makes the
call ``map_question`` with it, and the researcher is asked who the question is about and which
column is the outcome at once, ahead of the long repair tasks of the dictionary and the recipe.
A run that looks for its own question in the data has none to map and is left to the agent."""

from __future__ import annotations

from typing import Any

from logos_engine import Finish, RunContext, run_call_blocking
from logos_engine.framing import RULE, frame, nonce_for
from logos_engine.harness import Actor, Workspace
from logos_engine.provider import ProviderError, ServiceUnavailable
from pydantic import BaseModel, Field, ValidationError

from logos_dataset import consequences, derived, screen
from logos_dataset.ask import REPAIRS, SUBMIT, drop_empty, prompt_json, repair_problems
from logos_dataset.card import listed_levels
from logos_dataset.items import MAP_DRAFT, dictionary_call
from logos_dataset.prompts import load, render
from logos_dataset.tools.question import MapArgs, Requirement, _map_refusal
from logos_dataset.workspace import dictionary_of, is_exploring, put, question_rows


class MapAnswer(BaseModel):
    requirements: list[Requirement] = Field(min_length=1)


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


def _columns(ws: Workspace) -> list[dict[str, Any]]:
    listed = {v["name"]: listed_levels(v) for v in derived.cleaned_card(ws).get("variables", [])}
    return [
        drop_empty(
            {
                "name": r["column"],
                "label": r.get("label"),
                "meaning": r.get("meaning"),
                "type": r.get("type"),
                "levels": listed.get(r["column"]),
            }
        )
        for r in dictionary_of(ws)
    ]


def problems(ws: Workspace, question: str, args: Any) -> list[str]:
    """What is wrong with a draft ``args``: empty when ``map_question`` would take it."""
    try:
        answer = MapAnswer.model_validate(args)
        mapped = MapArgs(question=question, requirements=answer.requirements)
    except ValidationError as error:
        return [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()[:5]]
    found: list[str] = []
    kinds = {r.kind for r in mapped.requirements}
    found += [f"the map has no {k} requirement" for k in ("exposure", "outcome") if k not in kinds]
    if reason := _map_refusal(ws, mapped):
        found.append(reason)
    return found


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
    template = load("map")
    nonce = nonce_for(ctx, "draft-map")
    task = render(
        template["user"], question=question, columns=frame(prompt_json(_columns(ws)), nonce)
    )
    try:
        result = run_call_blocking(
            ctx,
            "draft_map",
            role="stage",
            system=f"{template['system']}\n\n{RULE}",
            task=task,
            finish=Finish(
                MapAnswer,
                lambda output, trace: [],
                validate=_check(ws, question, template["repair"]),
            ),
            repairs=REPAIRS,
            finish_name=SUBMIT,
        )
        answer = result.output
    except (ProviderError, ServiceUnavailable):
        answer = None
    stored = (
        {"requirements": [r.model_dump(mode="json") for r in answer.requirements]}
        if answer is not None
        else {"requirements": None}
    )
    put(ws, MAP_DRAFT, stored, Actor.code)


def settle(ctx: RunContext, ws: Workspace) -> None:
    """The work that needs a context between two tools: the screening that is due, the draft of
    the map, then the sentences on what the findings mean for the question."""
    screen.settle(ctx, ws)
    draft(ctx, ws)
    consequences.phrase(ctx, ws)
