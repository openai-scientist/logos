"""The researcher's confirmation of the exposure and the outcome of the question map. Only the
researcher confirms them: by approving the question this module asks, or by a sentence they typed
that code finds, word for word, in what they wrote."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Finish, Tool
from logos_engine.answering import under_answer
from logos_engine.context import RunContext
from logos_engine.framing import frame, nonce_for
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answer_ref,
    answer_text,
    answered_by,
    current_workspace,
)
from logos_engine.harness.calls import CallSpec, call_blocking
from logos_engine.harness.stage_review import RESEARCHER_NOTES
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset.ask import REPAIRS, SUBMIT, prompt_json
from logos_dataset.prompts import load, render
from logos_dataset.tools.common import on, refuse
from logos_dataset.tools.fitness import ROLE_KINDS, role_row
from logos_dataset.workspace import dictionary_of, put, question_rows

# Asked in co_work; at milestones it runs and the question at the end of the stage shows the
# unconfirmed pair, whose approval confirms it; in autopilot it runs and the rows stay the agent's.
CONFIRM_ROLES = ActionType(name="dataset.confirm_roles", group=ActionGroup.content_judgment)

#: The fields of a map row that name what it covers: the column and the label of the requirement.
_NAMES = ("column", "requirement")

_SUMMARY = (
    "Ask the researcher whether the exposure of the question map is the right column. Call it "
    "right after map_question stores a map, once. Their approval marks it as confirmed by them; "
    "a reply that names a wrong column is a change request: map the question again. The approval "
    "of define_outcome confirms the exposure together with the outcome, so after it nothing is "
    "asked here. "
    "When the researcher already confirmed the exposure and the outcome in words they typed (a "
    "note of a send-back), give the sentence exactly as they wrote it in `said`: nothing is asked "
    "again. Code refuses a sentence that is not in their words or that does not name both the "
    "exposure and the outcome by column or label. Use `said` only for a note that says the "
    "columns are right, never for one that corrects them."
)
_EXAMPLE = "confirm_roles()"
_TYPED_EXAMPLE = 'confirm_roles(said="paid tutoring is the exposure and G3 the outcome")'


class RolesArgs(BaseModel):
    said: str | None = Field(
        None,
        min_length=3,
        description="The words of the researcher that confirm the exposure and the outcome, copied "
        "exactly from their note. Leave it out to ask the researcher.",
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


def own_roles(ws: Workspace, kinds: tuple[str, ...] = ROLE_KINDS, **given: Any) -> list[str]:
    """Mark the rows of the map of these kinds as the researcher's; the columns it marked.
    ``given`` is the answer of the researcher the mark rests on (``Workspace.put``)."""
    rows = question_rows(ws)

    def mine(r: dict[str, Any]) -> bool:
        return role_row(r) and r["kind"] in kinds

    marked = [r["column"] for r in rows if mine(r) and r.get("coverage_by") != "researcher"]
    put(
        ws,
        "question_map",
        [{**r, "coverage_by": "researcher"} if mine(r) else r for r in rows],
        Actor.user,
        **given,
    )
    _own_marks(ws, {r["column"]: r["kind"] for r in rows if mine(r) and r.get("column")}, given)
    return marked


def _own_marks(ws: Workspace, kinds: dict[str, str], given: dict[str, Any]) -> None:
    """The role the map gives each of these columns (column to the kind of its row) is the
    researcher's in the dictionary too, so the record of the column's role names who decided it,
    as the map does. A column whose role is not that of its row keeps its mark."""
    rows = dictionary_of(ws)
    theirs = [
        {**r, "source_marks": {**r["source_marks"], "role": "researcher"}}
        if r.get("role") == kinds.get(r["column"])
        and (r.get("source_marks") or {}).get("role") != "researcher"
        else r
        for r in rows
    ]
    if theirs != rows:
        put(ws, "dictionary", theirs, Actor.user, **given)


#: What this question settles. The outcome is settled by the approval of ``define_outcome``, which
#: always asks about it, so asking about it here would put the same question twice.
ASKED_KINDS = ("exposure",)


def _pending(ws: Workspace) -> str | None:
    rows = question_rows(ws)
    if any(r["kind"] in ASKED_KINDS and role_row(r) and not _owned(r) for r in rows):
        return None
    exposures = [r for r in rows if r["kind"] in ASKED_KINDS]
    if not exposures:
        return "the map has no exposure row"
    if any(r.get("coverage") == "proxy" for r in exposures):
        return (
            "the exposure is covered only approximately (a proxy): that is already a stated limit "
            "of the fitness verdict and there is no column reading to confirm; to change it, map "
            "the question again with the column that measures it better"
        )
    if any(r.get("coverage") == "gap" for r in exposures):
        return "no column covers the exposure, so there is no column for the researcher to confirm"
    return "the researcher confirmed the exposure already"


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
    args = raw if isinstance(raw, RolesArgs) else RolesArgs.model_validate(raw)
    ws = current_workspace()
    if args.said is not None:
        return _confirm_typed(ctx, ws, args.said)
    if found := violations((*RULES, *ASK_RULES), ws):
        return observation(found)
    if answered_by() != "researcher":
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the exposure stays the agent's",
        }
    return accepted(confirmed=own_roles(ws, ASKED_KINDS, answer_ref=answer_ref()))


def _confirm_typed(ctx: RunContext, ws: Workspace, said_text: str) -> dict[str, Any]:
    """The roles confirmed by words the researcher typed: code finds the sentence word for word in
    their notes and in it the exposure and the outcome by name, so nothing is asked again."""
    if found := violations(RULES, ws):
        return observation(found)
    revision = getattr(ctx, "revision", None)
    earlier = (ws.get(RESEARCHER_NOTES) or {}).get("notes") or ()
    words = [*(getattr(revision, "notes", None) or ()), *earlier, answer_text()]
    if why := _refusal(ws, said_text, words):
        return refuse(why)
    with under_answer("quote:researcher_notes"):  # the sentence is theirs, found word for word
        theirs = {
            "answer_ref": "quote:researcher_notes",
            "said": "\n".join(w for w in words if w),
            "quote": said_text,
        }
        return accepted(confirmed=own_roles(ws, **theirs), said=said_text)


def _refusal(ws: Workspace, said_text: str, words: list[str]) -> str | None:
    """Why ``said_text`` does not confirm the exposure and the outcome, or None when it does: code
    finds it word for word in ``words`` (what the researcher wrote) and in it the exposure and the
    outcome by name."""
    if not any(w and _squeezed(said_text) in _squeezed(w) for w in words):
        searched = "\n".join(f"- {w}" for w in dict.fromkeys(words) if w)
        return (
            "that sentence is not in what the researcher wrote; only their own words confirm the "
            "exposure and the outcome, so copy the sentence exactly or call confirm_roles without "
            f"`said`. The words searched:\n{searched}"
        )
    said = _squeezed(said_text)
    rows = [r for r in question_rows(ws) if role_row(r)]
    for kind in ROLE_KINDS:
        names = {_squeezed(str(r[k])) for r in rows if r["kind"] == kind for k in _NAMES}
        if not any(n and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", said) for n in names):
            return (
                f"that sentence does not name the {kind}, by its column or its label; a "
                "confirmation names both the exposure and the outcome"
            )
    return None


NOTE_READ = "roles_note"


class _Said(BaseModel):
    sentence: str
    confirms: bool


NOTE_CALL = CallSpec(
    "read_roles_note",
    (),
    "the roles stay as they were",
    timeout_s=60,
)


def read_note(ctx: RunContext, ws: Workspace, note: str) -> bool:
    """A note the researcher wrote at a send-back, read by code before the agent revises: when it
    confirms the exposure and the outcome, they are the researcher's. One model call gives the
    sentence of the note that confirms them and whether it does; code then asks what the typed
    route asks (``_refusal``): the sentence is in the note word for word and names both. A refusal
    is kept as a decision of code. Runs in a worker thread (a blocking model call). True when the
    roles were confirmed."""
    rows = [r for r in question_rows(ws) if role_row(r) and r["kind"] in ROLE_KINDS]
    if not note.strip() or not rows or all(_owned(r) for r in rows):
        return False
    template = load("roles_note")
    roles = [{"kind": r["kind"], "column": r["column"], "label": r["requirement"]} for r in rows]
    task = render(
        template["user"],
        question=next((r["question"] for r in question_rows(ws)), ""),
        roles=prompt_json(roles),
        note=frame(note, nonce_for(ctx, "read-roles-note")),
    )
    result = call_blocking(
        ctx,
        NOTE_CALL,
        role="stage",
        system=template["system"],
        task=task,
        finish=Finish(_Said, lambda output, trace: []),
        repairs=REPAIRS,
        finish_name=SUBMIT,
    )
    if result is None or result.output is None or not result.output.confirms:
        return False
    sentence = result.output.sentence.strip()
    why = _refusal(ws, sentence, [note]) if sentence else "the model gave no sentence"
    put(
        ws,
        NOTE_READ,
        {"note": note, "sentence": sentence, "confirmed": why is None, "refusal": why},
        Actor.code,
    )
    if why:
        return False
    with under_answer("quote:researcher_notes"):  # the sentence is theirs, found word for word
        own_roles(ws, answer_ref="quote:researcher_notes", said=note, quote=sentence)
    return True


def roles_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_roles",
                describe(_SUMMARY, (*RULES, *ASK_RULES), [_EXAMPLE, _TYPED_EXAMPLE]),
                RolesArgs,
                _confirm_roles,
                mutates=True,
            ),
            CONFIRM_ROLES.name,
            describe=on(RolesArgs, _describe),
        ),
    ]
