"""The provenance tool: the researcher says when the data was collected, who made it and whether the
people consented. A model cannot know these and must not guess, so only a recorded reply of the
researcher fills them and the data card says Unknown for anything they did not say."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, answered_by, current_workspace
from pydantic import BaseModel, Field

from logos_dataset.workspace import put

SET_PROVENANCE = ActionType(
    name="dataset.set_provenance", group=ActionGroup.content_judgment, floor=Level.must_ask
)
FIELDS = ("collected_when", "created_by", "consent")
UNKNOWN = "Unknown"
_FIELD_MAX = 300


class ProvenanceArgs(BaseModel):
    collected_when: str = Field(
        UNKNOWN,
        max_length=_FIELD_MAX,
        description="When the data was collected, in the researcher's words, or Unknown.",
    )
    created_by: str = Field(
        UNKNOWN,
        max_length=_FIELD_MAX,
        description="Who made the dataset, in the researcher's words, or Unknown.",
    )
    consent: str = Field(
        UNKNOWN,
        max_length=_FIELD_MAX,
        description="Whether the people agreed to take part and to this use, in the "
        "researcher's words, or Unknown.",
    )


def _set_provenance(ctx: RunContext, args: ProvenanceArgs) -> dict[str, Any]:
    ws = current_workspace()
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying where the data came from
        return {
            "ok": True,
            "recorded": False,
            "note": "the researcher did not answer, so nothing is recorded and the data card "
            "says Unknown",
        }
    found = {name: getattr(args, name).strip() or UNKNOWN for name in FIELDS}
    put(ws, "provenance", found, Actor.user)
    return {"ok": True, "recorded": True, **found}


def provenance_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_provenance",
                "Ask the researcher when the data was collected, who made it and whether the "
                "people consented. Only their reply fills these and you never fill them from "
                "the data card or a guess: a part they do not know is Unknown.",
                ProvenanceArgs,
                _set_provenance,
                mutates=True,
            ),
            SET_PROVENANCE.name,
        )
    ]
