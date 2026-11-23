"""The researcher's confirmation of the exposure and the outcome of the question map. Only the
researcher confirms them: by approving the question this module asks, or by a sentence they typed
that code finds, word for word, in what they wrote."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answer_text,
    answered_by,
    current_workspace,
)
from logos_engine.harness.stage_review import RESEARCHER_NOTES
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset.tools.common import on, refuse
from logos_dataset.tools.fitness import ROLE_KINDS, role_row
from logos_dataset.workspace import dictionary_of, put, question_rows

# Asked in co_work; at milestones it runs and the question at the end of the stage shows the
# unconfirmed pair, whose approval confirms it; in autopilot it runs and the rows stay the agent's.
CONFIRM_ROLES = ActionType(name="dataset.confirm_roles", group=ActionGroup.content_judgment)
RECORD_TYPED_ROLES = ActionType(name="dataset.record_typed_roles", group=ActionGroup.technical_fix)

#: The fields of a map row that name what it covers: the column and the label of the requirement.
_NAMES = ("column", "requirement")

_SUMMARY = (
    "Ask the researcher whether the exposure of the question map is the right column. Call it "
    "right after map_question stores a map, once. Their approval marks it as confirmed by them; "
    "a reply that names a wrong column is a change request: map the question again. The outcome "
    "is confirmed by the approval of define_outcome, which asks about it, so it is not asked here."
)
_EXAMPLE = "confirm_roles()"
_TYPED_SUMMARY = (
    "Record that the researcher already confirmed the exposure and the outcome in words they "
    "typed (a note of a send-back). Give the sentence exactly as they wrote it in `said`; code "
    "refuses a sentence that is not in their words or that does not name both the exposure and "
    "the outcome by column or label. Use it only for a note that says the columns are right, "
    "never for one that corrects them."
)
_TYPED_EXAMPLE = 'record_typed_roles(said="paid tutoring is the exposure and G3 the outcome")'


class RolesArgs(BaseModel):
    pass


class TypedRolesArgs(BaseModel):
    said: str = Field(
        min_length=3,
        description="The words of the researcher that confirm the exposure and the outcome, copied "
        "exactly from their note.",
    )


def _squeezed(text: str) -> str:
    return " ".join(text.split()).casefold()


def _mapped(ws: Workspace) -> str | None:
    if any(role_row(r) for r in question_rows(ws)):
        return None
    return "the question map has no exposure or outcome that a column covers"


RULES = (
    ToolRule(
        "The question map names an exposure or an outcome that a column covers.",
        _mapped,
        "map the question with map_question first",
    ),
)


def own_roles(ws: Workspace, kinds: tuple[str, ...] = ROLE_KINDS) -> list[str]:
    """Mark the rows of the map of these kinds as the researcher's; the columns it marked."""
    rows = question_rows(ws)

    def mine(r: dict[str, Any]) -> bool:
        return role_row(r) and r["kind"] in kinds

    marked = [r["column"] for r in rows if mine(r) and r.get("coverage_by") != "researcher"]
    put(
        ws,
        "question_map",
        [{**r, "coverage_by": "researcher"} if mine(r) else r for r in rows],
        Actor.user,
    )
    return marked


#: What this question settles. The outcome is settled by the approval of ``define_outcome``, which
#: always asks about it, so asking about it here would put the same question twice.
ASKED_KINDS = ("exposure",)


def _pending(ws: Workspace) -> str | None:
    rows = question_rows(ws)
    if any(r["kind"] in ASKED_KINDS and role_row(r) and not _owned(r) for r in rows):
        return None
    return "the exposure of the map is confirmed by the researcher already, or no column covers it"


def _owned(row: dict[str, Any]) -> bool:
    return row.get("coverage_by") == "researcher"


ASK_RULES = (
    ToolRule(
        "An exposure of the map that a column covers is not confirmed by the researcher yet.",
        _pending,
        "ask nothing: the exposure stands as the researcher confirmed it",
    ),
)


def _describe(_: RolesArgs) -> str:
    """The exposure the researcher is asked about, with what its column is said to mean."""
    ws = current_workspace()
    meaning = {r["column"]: str(r.get("meaning") or "").strip() for r in dictionary_of(ws)}
    lines = []
    for r in question_rows(ws):
        if role_row(r) and r["kind"] in ASKED_KINDS and r.get("column"):
            said = f": {meaning[r['column']]}" if meaning.get(r["column"]) else ""
            lines.append(f"{r['kind']} = {r['column']} ({r['coverage']}){said}")
    asked = next((r["question"] for r in question_rows(ws)), "")
    head = f"For the question: {asked}\n"
    tail = "\nThe outcome is confirmed when you approve it in the outcome question."
    return head + "\n".join(lines) + tail if lines else "The map of the question."


def _confirm_roles(ctx: RunContext, raw: Any) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations((*RULES, *ASK_RULES), ws):
        return observation(found)
    if answered_by() != "researcher":
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the exposure stays the agent's",
        }
    return accepted(confirmed=own_roles(ws, ASKED_KINDS))


def _record_typed_roles(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, TypedRolesArgs) else TypedRolesArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(RULES, ws):
        return observation(found)
    revision = getattr(ctx, "revision", None)
    earlier = (ws.get(RESEARCHER_NOTES) or {}).get("notes") or ()
    words = [*(getattr(revision, "notes", None) or ()), *earlier, answer_text()]
    if not any(w and _squeezed(args.said) in _squeezed(w) for w in words):
        searched = "\n".join(f"- {w}" for w in dict.fromkeys(words) if w)
        return refuse(
            "that sentence is not in what the researcher wrote; only their own words confirm the "
            "exposure and the outcome, so copy the sentence exactly or ask with confirm_roles. "
            f"The words searched:\n{searched}"
        )
    said = _squeezed(args.said)
    rows = [r for r in question_rows(ws) if role_row(r)]
    for kind in ROLE_KINDS:
        names = {_squeezed(str(r[k])) for r in rows if r["kind"] == kind for k in _NAMES}
        if not any(n and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", said) for n in names):
            return refuse(
                f"that sentence does not name the {kind}, by its column or its label; a "
                "confirmation names both the exposure and the outcome"
            )
    return accepted(confirmed=own_roles(ws), said=args.said)


def roles_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_roles",
                describe(_SUMMARY, (*RULES, *ASK_RULES), [_EXAMPLE]),
                RolesArgs,
                _confirm_roles,
                mutates=True,
            ),
            CONFIRM_ROLES.name,
            describe=on(RolesArgs, _describe),
        ),
        HarnessTool(
            Tool(
                "record_typed_roles",
                describe(_TYPED_SUMMARY, RULES, [_TYPED_EXAMPLE]),
                TypedRolesArgs,
                _record_typed_roles,
                mutates=True,
            ),
            RECORD_TYPED_ROLES.name,
        ),
    ]
