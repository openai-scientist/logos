"""The tool that states what an empty cell of a column means when the documentation says so. It
records a finding and a line of the data card and asks the researcher; it fills no cell."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset import documents
from logos_dataset.tools.common import has_codebook
from logos_dataset.workspace import dictionary_of, put, put_anomalies

STATE_BLANK_MEANING = ActionType(
    name="dataset.state_blank_meaning", group=ActionGroup.content_judgment
)
BLANK_MEANING = "blank_meaning"


class BlankMeaningArgs(BaseModel):
    column: str
    meaning: str = Field(
        min_length=1,
        description="What an empty cell of the column stands for, as the passage says it.",
    )
    quote: str = Field(
        description="The exact passage of the documentation that says what an empty cell of this "
        "column means, copied from read_document: it names the column, speaks of an empty or "
        "blank cell and states the meaning."
    )


_SUMMARY = (
    "State that an empty cell of a column has the meaning the documentation gives it (an empty "
    "WorkExp means 0), with the exact passage. It records a finding and a line of the data card "
    "for the researcher to decide; it fills no cell."
)
_EXAMPLE = (
    'state_blank_meaning(column="WorkExp", meaning="0", quote="If you leave WorkExp blank, it '
    'means 0 (unpaid).")'
)


@dataclass(frozen=True)
class _Call:
    ws: Workspace
    column: str
    meaning: str
    quote: str
    min_chars: int

    @property
    def read(self) -> bool:
        return has_codebook(self.ws)

    @property
    def listed(self) -> bool:
        return self.column in {r["column"] for r in dictionary_of(self.ws)}


def _documented(call: _Call) -> str | None:
    if call.read:
        return None
    return "no documentation was read for this dataset, so no passage can back a meaning"


def _known(call: _Call) -> str | None:
    return None if call.listed else f"there is no column {call.column}"


def _quoted(call: _Call) -> str | None:
    if not call.read:
        return None
    return documents.quote_refusal(call.ws, call.quote, call.min_chars, levels=[call.meaning])


def _names(call: _Call) -> str | None:
    if not call.read or _quoted(call):
        return None
    if documents.names_columns(call.ws, call.quote, [call.column]):
        return None
    return f"this quote does not name {call.column} or the label the file gave it"


def _says(call: _Call) -> str | None:
    if not call.read or _quoted(call):
        return None
    if documents.says_blank(call.quote):
        return None
    return "this quote does not say what an empty cell means: quote a sentence about it"


RULES = (
    ToolRule(
        "Documentation was read for this dataset.",
        _documented,
        "call read_document first, or leave the empty cells as they are",
    ),
    ToolRule(
        "The column is a column of the dictionary.",
        _known,
        "name a column of the dictionary",
    ),
    ToolRule(
        "The quote is a passage of the documentation the run read, copied exactly from one page, "
        "long enough to stand for a passage, and it states the meaning.",
        _quoted,
        "copy the passage exactly from read_document, with the words of the meaning in it",
    ),
    ToolRule(
        "The quote names the column or the label the file gave it.",
        _names,
        "quote a passage that names the column",
    ),
    ToolRule(
        "The quote speaks of an empty or blank cell.",
        _says,
        "quote a sentence that says what an empty cell means",
    ),
)


def _schema(ws: Workspace) -> dict[str, Any]:
    columns = [r["column"] for r in dictionary_of(ws)]
    return {
        "type": "object",
        "properties": {
            "column": {"type": "string", **({"enum": columns} if columns else {})},
            "meaning": {
                "type": "string",
                "minLength": 1,
                "description": "What an empty cell of the column stands for, as the passage "
                "says it.",
            },
            "quote": {
                "type": "string",
                "description": "The exact passage of the documentation that says what an empty "
                "cell of this column means, copied from read_document: it names the column, "
                "speaks of an empty or blank cell and states the meaning.",
            },
        },
        "required": ["column", "meaning", "quote"],
    }


def _state_blank_meaning(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, BlankMeaningArgs) else BlankMeaningArgs.model_validate(raw)
    ws = current_workspace()
    found = violations(
        RULES, _Call(ws, args.column, args.meaning, args.quote, ctx.settings.quote_min_chars)
    )
    if found:
        return observation(found)
    line = (
        f"The documentation says an empty {args.column} means {args.meaning}; the cells were not "
        "filled. Does an empty cell of this column mean that for the question? The researcher "
        "decides."
    )
    put_anomalies(
        ws,
        [
            {
                "id": f"{BLANK_MEANING}:{args.column}",
                "kind": BLANK_MEANING,
                "columns": [args.column],
                "text": line,
                "evidence": documents.evidence_of(ws, args.quote),
                "source": "documentation",
            }
        ],
    )
    card = dict(ws.get("data_card") or {})
    gaps = [g for g in card.get("gaps", []) if not g.startswith(f"{BLANK_MEANING}:{args.column}:")]
    card["gaps"] = [*gaps, f"{BLANK_MEANING}:{args.column}: {line}"]
    put(ws, "data_card", card)
    return accepted(recorded=f"{BLANK_MEANING}:{args.column}", next="the researcher is asked")


def blank_meaning_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "state_blank_meaning",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                BlankMeaningArgs,
                _state_blank_meaning,
                mutates=True,
            ),
            STATE_BLANK_MEANING.name,
            schema=_schema,
        )
    ]
