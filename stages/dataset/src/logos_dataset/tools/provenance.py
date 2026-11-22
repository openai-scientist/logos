"""The provenance tool: the one question about where the data came from. It carries a prefill that
code builds from what the documentation says (the quoted method notes), the source attributes the
agent stated and the confirmed key; the researcher approves it or corrects it, and their answer is
what stands: one record of each part (``ORIGIN_PART``), and the source attributes confirmed with it.
The parts are who made the data, when, where and how it was collected, how the people were sampled,
what one row is, whether the people consented, the licence and the citation if any, and how each
group of columns was measured and over what period. A model cannot know these and must not guess,
so only a recorded reply of the researcher fills them. Every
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

from logos_dataset import method_notes, record
from logos_dataset.record import FIELDS, NOT_STATED
from logos_dataset.tools.common import on
from logos_dataset.tools.dictionary import attributes_question, confirm_attributes
from logos_dataset.workspace import dictionary_of, put

SET_PROVENANCE = ActionType(
    name="dataset.set_provenance", group=ActionGroup.content_judgment, floor=Level.must_ask
)
_FIELD_MAX = 500

_SUMMARY = (
    "Ask the researcher once, in one question, where the data came from: who collected it, when, "
    "where and how; how the people were sampled; what one row is; whether the people consented; "
    "the licence and the citation if any; how each group of columns was measured and over what "
    "period. Code prefills what the quoted method notes, the source attributes and the confirmed "
    "key say, for a part you leave out, and shows it in the question; the researcher approves it "
    "or corrects it, and their approval also confirms the source attributes. Only their reply "
    "fills these and you never fill them from the data card or a guess: a part with no prefill "
    f"that they leave out is recorded as '{NOT_STATED}' and stands as a limit. Every part is "
    "optional."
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
    sampling: str = Field(
        NOT_STATED,
        description="How the people were chosen (a draw by chance, everyone, volunteers, those "
        "within reach), in the researcher's words.",
    )
    unit: str = Field(
        NOT_STATED,
        description="What one row is (a student, a visit, a household), in the researcher's words.",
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
    source_url: str = Field(
        NOT_STATED,
        description="The web address where the data is published, if it has one, as the "
        "documentation gives it.",
    )
    measured_how: str = Field(
        NOT_STATED,
        description="How each group of columns was measured (for example grades from school "
        "records, the other columns from a questionnaire), in the researcher's words.",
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


def _statement(note: dict[str, Any] | None) -> str:
    return "" if not note or note.get("silent") else str(note.get("statement") or "")


def _measured(ws: Any, notes: dict[str, Any], attributes: dict[str, Any]) -> str:
    """How each group of columns was measured: the groups the agent stated, each with what the
    documentation says of its columns (else the way of measuring), then the columns the
    documentation describes outside any group, then the rest of the table."""
    scales = {
        topic.removeprefix(method_notes.SCALE): _statement(note).rstrip(".")
        for topic, note in notes.items()
        if topic.startswith(method_notes.SCALE) and _statement(note)
    }
    groups = attributes.get("measurement_groups") or []
    lines, covered = [], set()
    for group in groups:
        columns = group["columns"]
        covered |= set(columns)
        said = " ".join(dict.fromkeys(scales[c] for c in columns if c in scales))
        lines.append(
            f"{', '.join(columns)}: {said or record.attribute_words(group['measurement'])}"
        )
    lines += [f"{column}: {text}" for column, text in scales.items() if column not in covered]
    overall = attributes.get("measurement")
    if overall and groups:
        lines.append(f"the other columns: {record.attribute_words(overall)}")
    elif overall and not lines:
        lines.append(record.attribute_words(overall))
    return "; ".join(lines)


def _sampling(attributes: dict[str, Any]) -> str:
    sampling = attributes.get("sampling")
    if not sampling:
        return ""
    text = f"{sampling} ({record.attribute_words(sampling)})"
    if larger := attributes.get("larger_set"):
        text += f"; drawn from {larger}"
    if represents := attributes.get("represents"):
        text += f"; stands for that group: {record.attribute_words(represents)}"
    return text


def _unit(ws: Any) -> str:
    for row in dictionary_of(ws):
        if row.get("role") == "key" and row.get("key_confirmed") and row.get("meaning"):
            return f"each row is identified by {row['column']}: {row['meaning']}"
    return ""


def prefill(ws: Any) -> dict[str, str]:
    """What the run read of where the data came from, for the parts the researcher has not said:
    the quoted method notes (recruitment, period, the scale of each column), the source attributes
    the agent stated, and the key the researcher confirmed. A proposal until they approve it."""
    notes = method_notes.notes(ws)
    attributes = ws.get("source_attributes") or {}
    found = {
        "collected_how": _statement(notes.get(method_notes.RECRUITMENT)),
        "collected_when": _statement(notes.get(method_notes.PERIOD)),
        "sampling": _sampling(attributes),
        "unit": _unit(ws),
        "measured_how": _measured(ws, notes, attributes),
    }
    return {name: text for name, text in found.items() if text}


def _merged(ws: Any, args: ProvenanceArgs) -> dict[str, str]:
    """The parts of the question: what was given, else the prefill, else not stated."""
    proposed = prefill(ws)
    parts = {}
    for name in FIELDS:
        given = getattr(args, name).strip()
        parts[name] = given if given and given != NOT_STATED else proposed.get(name, NOT_STATED)
    return parts


def _describe(args: ProvenanceArgs) -> str:
    """The one question: each part as it will stand, the passages the prefill rests on, and the
    statements about the source that the approval confirms."""
    ws = current_workspace()
    lines = [
        "Where the data came from. Approve to confirm all of this, or answer no and type what "
        "is wrong; a part marked not stated stays a limit.",
        *record.provenance_lines(_merged(ws, args)),
    ]
    for topic, note in method_notes.notes(ws).items():
        if _statement(note):
            found = note["evidence"]
            lines.append(f'Documentation, {method_notes.label(topic)}: "{found["quote"]}"')
    if ws.get("source_attributes"):
        lines += ["", "Your approval also confirms what is stated of the source:", ""]
        lines.append(attributes_question())
    return "\n".join(lines)


def _set_provenance(ctx: RunContext, args: ProvenanceArgs) -> dict[str, Any]:
    ws = current_workspace()
    parts = _merged(ws, args)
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
    # The same approval confirms the statements about the source the question showed.
    attributes = ws.get("source_attributes")
    open_ = confirm_attributes(ws, attributes)[1] if attributes else set()
    return accepted(
        recorded=True,
        **stored,
        **({"attributes_not_known": sorted(open_)} if open_ else {}),
    )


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
            describe=on(ProvenanceArgs, _describe),
        )
    ]
