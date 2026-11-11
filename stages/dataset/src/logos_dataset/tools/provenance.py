"""The provenance tool: the researcher says when the data was collected, who made it and whether the
people consented. A model cannot know these and must not guess, so only a recorded reply of the
researcher fills them and the data card says Unknown for anything they did not say."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, answered_by, current_workspace
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset.workspace import put

SET_PROVENANCE = ActionType(
    name="dataset.set_provenance", group=ActionGroup.content_judgment, floor=Level.must_ask
)
FIELDS = ("collected_when", "created_by", "consent")
UNKNOWN = "Unknown"
_FIELD_MAX = 300

_SUMMARY = (
    "Ask the researcher when the data was collected, who made it and whether the people "
    "consented. Only their reply fills these and you never fill them from the data card or a "
    "guess: a part they do not know is Unknown."
)
_EXAMPLE = (
    'set_provenance(collected_when="Spring 2024", created_by="Department of Sociology", '
    'consent="Unknown")'
)


class ProvenanceArgs(BaseModel):
    collected_when: str = Field(
        UNKNOWN, description="When the data was collected, in the researcher's words, or Unknown."
    )
    created_by: str = Field(
        UNKNOWN, description="Who made the dataset, in the researcher's words, or Unknown."
    )
    consent: str = Field(
        UNKNOWN,
        description="Whether the people agreed to take part and to this use, in the "
        "researcher's words, or Unknown.",
    )


@dataclass(frozen=True)
class _Call:
    parts: dict[str, str]


def _short(call: _Call) -> str | None:
    long = [name for name, text in call.parts.items() if len(text) > _FIELD_MAX]
    if not long:
        return None
    return f"{', '.join(long)} longer than {_FIELD_MAX} characters"


RULES = (
    ToolRule(
        f"Each part is at most {_FIELD_MAX} characters.",
        _short,
        "state the part in fewer characters, in the researcher's words",
    ),
)


def _set_provenance(ctx: RunContext, args: ProvenanceArgs) -> dict[str, Any]:
    ws = current_workspace()
    parts = {name: getattr(args, name) for name in FIELDS}
    if found := violations(RULES, _Call(parts)):
        return observation(found)
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying where the data came from
        return {
            "ok": True,
            "recorded": False,
            "note": "the researcher did not answer, so nothing is recorded and the data card "
            "says Unknown",
        }
    stored = {name: text.strip() or UNKNOWN for name, text in parts.items()}
    put(ws, "provenance", stored, Actor.user)
    return accepted(recorded=True, **stored)


def provenance_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_provenance",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                ProvenanceArgs,
                _set_provenance,
                mutates=True,
            ),
            SET_PROVENANCE.name,
        )
    ]
