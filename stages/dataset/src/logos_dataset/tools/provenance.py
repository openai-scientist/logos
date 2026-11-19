"""The provenance tool: the researcher says where the data came from, in one answer: who made it,
when, where and how it was collected, whether the people consented, the licence and the citation
if any, and how the exposure and outcome columns were measured and over what period. A model
cannot know these and must not guess, so only a recorded reply of the researcher fills them. Every
part is optional: a part they did not say reads "not stated by the researcher" and the snapshot
states it as a limit. Nothing here blocks a run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Level
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, answered_by, current_workspace
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset.record import FIELDS, NOT_STATED
from logos_dataset.workspace import put

SET_PROVENANCE = ActionType(
    name="dataset.set_provenance", group=ActionGroup.content_judgment, floor=Level.must_ask
)
_FIELD_MAX = 500

_SUMMARY = (
    "Ask the researcher once, in one question, where the data came from: who collected it, when, "
    "where and how; whether the people consented; the licence and the citation if any; how the "
    "exposure and outcome columns were measured and over what period. Only their reply fills "
    "these and you never fill them from the data card or a guess: a part they leave out is "
    f"recorded as '{NOT_STATED}' and stands as a limit. Every part is optional."
)
_EXAMPLE = (
    'set_provenance(created_by="Department of Sociology", collected_when="Spring 2024", '
    'collected_where="Four clinics in one city", collected_how="Clinic records")'
)


class ProvenanceArgs(BaseModel):
    created_by: str = Field(
        NOT_STATED, description="Who made or collected the dataset, in the researcher's words."
    )
    collected_when: str = Field(
        NOT_STATED, description="When the data was collected, in the researcher's words."
    )
    collected_where: str = Field(
        NOT_STATED,
        description="The setting and region the data was collected in, in the researcher's words.",
    )
    collected_how: str = Field(
        NOT_STATED,
        description="How the rows were collected (a survey, records, a register, a trial), in the "
        "researcher's words.",
    )
    consent: str = Field(
        NOT_STATED,
        description="Whether the people agreed to take part and to this use, in the "
        "researcher's words.",
    )
    licence: str = Field(
        NOT_STATED, description="The licence of the data, if it has one, in the researcher's words."
    )
    citation: str = Field(
        NOT_STATED,
        description="How to cite the data, if there is a reference, as the researcher gave it.",
    )
    measured_how: str = Field(
        NOT_STATED,
        description="How the exposure and the outcome columns were measured, in the researcher's "
        "words.",
    )
    measured_period: str = Field(
        NOT_STATED,
        description="Over what period the exposure and the outcome were measured, in the "
        "researcher's words.",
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
            "says not stated by the researcher",
        }
    stored = {name: text.strip() or NOT_STATED for name, text in parts.items()}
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
