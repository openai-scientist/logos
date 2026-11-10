"""The sensitive attributes tool: the researcher says whether a column that code marked holds a
sensitive attribute of a person. Only a recorded reply of the researcher changes a mark."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, answered_by, current_workspace
from pydantic import BaseModel, Field

from logos_dataset.sensitive import answers_of
from logos_dataset.tools.common import refuse
from logos_dataset.workspace import put

CONFIRM_SENSITIVE = ActionType(name="dataset.confirm_sensitive", group=ActionGroup.pinned)


class SensitiveArgs(BaseModel):
    column: str
    answer: Literal["yes", "no"] = Field(
        description="yes: the column holds a sensitive attribute of a person (sex or gender, "
        "ethnicity or race, income, health, religion). no: it does not."
    )


def _confirm_sensitive(ctx: RunContext, args: SensitiveArgs) -> dict[str, Any]:
    ws = current_workspace()
    found = dict((ws.get("sensitive") or {}).get("marks", {}))
    if args.column not in found:
        return refuse(f"{args.column} is not a column that code marked as sensitive")
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying it
        return {
            "ok": True,
            "confirmed": False,
            "note": "the researcher did not answer, so the mark of code stays",
        }
    answers = {**answers_of(ws), args.column: args.answer == "yes"}
    # The researcher approved this call, so the new version is theirs.
    put(ws, "sensitive", {"marks": found, "answers": answers}, Actor.user)
    return {"ok": True, "column": args.column, "answer": args.answer}


def sensitive_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_sensitive",
                "Ask the researcher whether a column that the object sensitive lists holds a "
                "sensitive attribute of a person. Ask it once for every marked column. Their "
                "reply fills the data card; a column they deny loses its mark, and a column "
                "with no reply keeps the code's mark.",
                SensitiveArgs,
                _confirm_sensitive,
                mutates=True,
            ),
            CONFIRM_SENSITIVE.name,
        )
    ]
