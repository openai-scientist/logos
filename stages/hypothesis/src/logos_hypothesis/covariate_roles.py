"""The researcher says what each third column is to a pair, once, before the set is selected.

A role an agent argued or a second reading gave is a proposal; the design stage adjusts for a
column only on a role the researcher stands behind, and the plan's confounders are the common
causes in force. One question lists every third column whose role is not the researcher's yet, the
conflicts first (two readings that disagree, a role the parts leave open, a role that a rival of
another kind contradicts), each with what the records say of it and the sources they rest on. The
researcher confirms the roles as they stand, or types their own words, which are read and recorded
through the stage's statement frame. Only a researcher's answer writes a record in their name: with
an away researcher, an auto run or no answer the roles stay the agent's proposals, as the agent's
records. The question is asked once."""

from __future__ import annotations

import asyncio
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_contract.handoff import RivalKind
from logos_contract.handoff_decisions import COVARIATE_ROLE, DERIVED_ROLES, Decision, role_subject
from logos_engine import Tool, statements
from logos_engine.answering import OptionSets
from logos_engine.context import Answer, AskOption, RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.permissions import policy_for
from logos_engine.harness.questions import owed
from pydantic import BaseModel

from logos_hypothesis import ledger, roles
from logos_hypothesis.evidence import rivals
from logos_hypothesis.hypotheses import _hypotheses

CONFIRM_ROLES = ActionType(
    name="hypothesis.confirm_covariate_roles", group=ActionGroup.read_compute
)
TOOL = "confirm_covariate_roles"
#: The workspace object that says the question was put: ``{"rows": [subject, ...], "by": ...}``.
ASKED = "covariate_roles_asked"
CONFIRM, LEAVE = "confirm", "leave"
_KEY = "said:covariate_roles"
_WHY = (
    "Only you can say what a column is to the exposure and the outcome. The design adjusts for a "
    "column on a role you stand behind; a role nobody confirmed stays a proposal."
)
_ROLE_WORDS = {
    "common_cause": "a common cause",
    "mediator": "a step between the exposure and the outcome",
    "collider": "changed by both the exposure and the outcome",
    "not_a_cause": "neither a cause of the exposure nor of the outcome",
    "cannot_tell": "a role the parts leave open",
    "contested": "a role two readings give differently",
}
#: The kinds of rival that say a column is not a common cause.
_NOT_COMMON = (RivalKind.mediator.value, RivalKind.selection.value)


class _NoArgs(BaseModel):
    pass


def _rival_kinds(ws: Workspace) -> dict[tuple[str, str, str], list[str]]:
    """The kinds of the rivals that name each column, by (exposure, outcome, column)."""
    told = ws.get(rivals.RIVALS) or {}
    found: dict[tuple[str, str, str], list[str]] = {}
    for h in _hypotheses(ws):
        for rival in (told.get(h["id"]) or {}).get("rivals") or []:
            for column in rival.get("columns") or []:
                for e, o in ledger.pairs(h):
                    kinds = found.setdefault((e, o, column), [])
                    if rival["kind"] not in kinds:
                        kinds.append(rival["kind"])
    return found


def _conflict(record: Decision, kinds: list[str]) -> str | None:
    """Why the role in force of a column cannot simply be confirmed, or None."""
    if record.value == "contested":
        return f"two readings disagree: {record.reason}"
    if record.value == "cannot_tell":
        return "the parts the role is read from leave it open"
    if record.value == "common_cause" and (bad := [k for k in kinds if k in _NOT_COMMON]):
        return f"a rival of kind {', '.join(bad)} names it, which a common cause is not"
    if (
        record.value in DERIVED_ROLES
        and record.value != "common_cause"
        and RivalKind.confounder.value in kinds
    ):
        return f"a confounder rival names it, but its role is {record.value.replace('_', ' ')}"
    return None


def rows(ws: Workspace) -> list[dict[str, Any]]:
    """The columns the question lists: each third column of a pair whose role in force is not the
    researcher's, with the conflict that stops it being confirmed as it stands, conflicts first."""
    held = ledger.held(ws)
    kinds = _rival_kinds(ws)
    found = []
    for (e, o), columns in roles.columns_by_pair(ws).items():
        for column in columns:
            subject = role_subject(e, o, column)
            record = ledger.in_force(held, COVARIATE_ROLE, subject)
            if record is None or record.by == "researcher":
                continue
            found.append(
                {
                    "subject": subject,
                    "exposure": e,
                    "outcome": o,
                    "column": column,
                    "record": record,
                    "conflict": _conflict(record, kinds.get((e, o, column), [])),
                }
            )
    return sorted(found, key=lambda r: r["conflict"] is None)


def _line(row: dict[str, Any]) -> str:
    record: Decision = row["record"]
    role = _ROLE_WORDS.get(str(record.value), str(record.value))
    sources = ", ".join(record.evidence_refs) or "none, the parts are assumed"
    head = f"- {row['column']} for {row['exposure']} and {row['outcome']}: {role}"
    note = f" (conflict: {row['conflict']})" if row["conflict"] else ""
    return f"{head}{note}. {record.reason or 'no reason recorded'} Sources: {sources}."


def question(found: list[dict[str, Any]]) -> str:
    return "\n".join(
        [
            "What is each of these columns to the exposure and the outcome? Conflicts come first.",
            *(_line(r) for r in found),
            "Confirm the roles that have no conflict as they stand, or type the role of each "
            "column in your own words. A conflict stays open until you say what the column is.",
        ]
    )


def _confirm(ws: Workspace, found: list[dict[str, Any]], answer: Answer) -> list[str]:
    """Record the researcher's confirmation of each role that has no conflict, on their answer;
    the refusals, and the roles their answer did not allow as theirs."""
    refused = []
    for row in found:
        record: Decision = row["record"]
        if row["conflict"] or record.value not in DERIVED_ROLES or record.value == "cannot_tell":
            continue
        why = ledger.note(
            ws,
            kind=COVARIATE_ROLE,
            subject=row["subject"],
            value=record.value,
            by="researcher",
            reason=f"the researcher confirmed it: {record.reason}".strip(": "),
            evidence_refs=[*record.evidence_refs, _KEY],
            answer=answer,
        )
        made = ledger.in_force(ledger.held(ws), COVARIATE_ROLE, row["subject"])
        if why is None and made is not None and made.by != "researcher":
            why = made.reason
        refused += [why] if why else []
    return refused


def _take(ctx: RunContext, ws: Workspace, text: str) -> dict[str, Any]:
    frame = ledger.statement_frame(ws)
    return statements.take(ctx, ws, text, frame, _KEY) if frame is not None else {}


async def _ask(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    ledger.record_after_roles(ws)  # a column the researcher placed after the exposure
    # the second reading of each role is made before the question, so the conflicts come first
    await asyncio.to_thread(roles.challenge, ctx, ws)
    found = rows(ws)
    if ws.get(ASKED) is not None or not found:
        return {"asked": False}
    options = [
        AskOption(
            id=LEAVE,
            label="Leave them as the agent's proposals",
            description="nothing is recorded in your name; the roles stay the agent's proposals",
        ),
        AskOption(
            id=CONFIRM,
            label="Confirm the roles without a conflict as mine",
            description="each is recorded as your decision, with the sources it rests on",
            sets=[OptionSets(kind=COVARIATE_ROLE)],
        ),
    ]
    if owed(ctx):
        # a role is a reading of the parts the agent proposes and a second reading checks; what
        # only the researcher can settle (when a column was recorded) is asked where it is used,
        # so the roles stay proposals and each conflict stays an open limit, and the stage review
        # says so
        ws.put(ASKED, {"rows": [r["subject"] for r in found], "by": "code"}, Actor.code)
        open_ = [r["column"] for r in found if r["conflict"]]
        ws.note_decided(
            f"Column roles: {len(found)} stay the agent's proposals, none confirmed as yours"
            + (f"; open conflicts: {', '.join(dict.fromkeys(open_))}" if open_ else "")
            + ". To set one, say what the column is in your note."
        )
        return {"asked": True, "recorded": False}
    if policy_for(ctx.request).presence is Presence.away:
        ctx.assume(
            "What is each third column to the exposure and the outcome?",
            [o.label for o in options],
            options[0].label,
            "the researcher is away",
        )
        ws.put(ASKED, {"rows": [r["subject"] for r in found], "by": "code"}, Actor.code)
        return {"asked": True, "recorded": False}
    answer = await ctx.ask_async(question(found), options, LEAVE, _WHY, counted=False, sealed=True)
    told: dict[str, Any] = {"asked": True, "recorded": False}
    if answer.by == "researcher":
        if answer.option_id == CONFIRM:
            told["refused"] = _confirm(ws, found, answer)
            told["recorded"] = True
        elif answer.text.strip():
            told |= await asyncio.to_thread(_take, ctx, ws, answer.text.strip())
    ws.put(
        ASKED,
        {"rows": [r["subject"] for r in found], "by": answer.by},
        Actor.code,  # that the question was put is code's note; their decision is the records
    )
    return told


def feedback(ws: Workspace) -> list[str]:
    """What the agent still owes the researcher about roles, as advice and never a block: the third
    columns whose role is not theirs while the question has not been put."""
    if ws.get(ASKED) is not None or not (found := rows(ws)):
        return []
    return [
        f"{len(found)} third columns have a role the researcher has not confirmed: ask them with "
        f"{TOOL} before select_set, or leave the roles as proposals"
    ]


def unconfirmed_gaps(ws: Workspace) -> list[str]:
    """The roles that stay proposals at the hand-off, as a stated limit: the design stage adjusts
    only for a role the researcher stands behind."""
    found = rows(ws)
    return (
        [f"covariate roles: {len(found)} third columns have a role nobody confirmed (proposals)"]
        if found
        else []
    )


def tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                "Ask the researcher what each third column is to the exposure and the outcome, "
                "conflicts first, and record the roles they confirm or state. Call it after the "
                "hypotheses and their rivals are written, since the rivals name third columns, "
                "and before select_set; it asks once, and a role nobody confirmed stays a "
                "proposal the hand-off states as a limit.",
                _NoArgs,
                _ask,
                mutates=True,
            ),
            CONFIRM_ROLES.name,
        )
    ]
