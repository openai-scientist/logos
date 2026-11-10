"""The tool that states what an empty cell of a column means when the documentation says so. It
records a finding and a line of the data card and asks the researcher; it fills no cell."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, current_workspace
from pydantic import BaseModel, Field

from logos_dataset import documents
from logos_dataset.tools.common import has_codebook, refuse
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


def _refusal(ctx: RunContext, args: BlankMeaningArgs) -> str | None:
    ws = current_workspace()
    if not has_codebook(ws):
        return "no documentation was read for this dataset, so no passage can back a meaning"
    if args.column not in {r["column"] for r in dictionary_of(ws)}:
        return f"there is no column {args.column}"
    if reason := documents.quote_refusal(
        ws, args.quote, ctx.settings.quote_min_chars, levels=[args.meaning]
    ):
        return reason
    if not documents.names_columns(ws, args.quote, [args.column]):
        return f"this quote does not name {args.column} or the label the file gave it"
    if not documents.says_blank(args.quote):
        return "this quote does not say what an empty cell means: quote a sentence about it"
    return None


def _state_blank_meaning(ctx: RunContext, args: BlankMeaningArgs) -> dict[str, Any]:
    if reason := _refusal(ctx, args):
        return refuse(reason)
    ws = current_workspace()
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
    return {
        "ok": True,
        "recorded": f"{BLANK_MEANING}:{args.column}",
        "next": "the researcher is asked",
    }


def blank_meaning_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "state_blank_meaning",
                "State that an empty cell of a column has the meaning the documentation gives it "
                "(an empty WorkExp means 0), with the exact passage. Code refuses a passage that "
                "is not there, that does not name the column, that does not speak of an empty "
                "cell or that does not state the meaning. It records a finding and a line of the "
                "data card for the researcher to decide; it fills no cell.",
                BlankMeaningArgs,
                _state_blank_meaning,
                mutates=True,
            ),
            STATE_BLANK_MEANING.name,
        )
    ]
