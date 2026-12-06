"""The tool that proposes variants of the question (see ``logos_dataset.variants``)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import variants
from logos_dataset.tools.common import enum_of
from logos_dataset.workspace import complete_columns

PROPOSE_VARIANT = ActionType(name="dataset.propose_variant", group=ActionGroup.content_judgment)

_SUMMARY = (
    "Most rows of the table do not fill every column of the question. Propose up to three "
    "variants: the question with one column replaced by another column the table already has, "
    "which fills more rows. Send an empty list when no column can stand in. The variants go on "
    "the data card as options; the question of the researcher is not changed."
)
_EXAMPLE = (
    'propose_variant(variants=[{"replace": "JobSat", "with": "WorkLifeBalance", "why": "Both '
    'ask how the person feels about the job."}])'
)


class ProposeVariantArgs(BaseModel):
    variants: list[dict[str, str]]


def _schema(ws: Workspace) -> dict[str, Any]:
    """The columns of both arguments are enums built from the table; before there is a table they
    stay open, because a provider answers nothing to a tool with an empty choice."""
    replace: dict[str, Any] = {"type": "string"}
    with_: dict[str, Any] = {"type": "string"}
    enum_of(replace, complete_columns(ws))
    enum_of(with_, variants.usable(ws))
    return {
        "type": "object",
        "properties": {
            "variants": {
                "type": "array",
                "maxItems": variants.MAX_VARIANTS,
                "items": {
                    "type": "object",
                    "properties": {
                        "replace": replace,
                        "with": with_,
                        "why": {"type": "string"},
                    },
                    "required": ["replace", "with", "why"],
                },
            }
        },
        "required": ["variants"],
    }


def _propose_variant(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = (
        args if isinstance(args, ProposeVariantArgs) else ProposeVariantArgs.model_validate(args)
    )
    ws = current_workspace()
    call = variants.Call(ctx, ws, list(given.variants))
    found = violations(variants.RULES, call)
    if found:
        return observation(found)
    variants.record(call)
    return accepted(stored=len(given.variants))


def variant_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_variant",
                describe(_SUMMARY, variants.RULES, [_EXAMPLE]),
                ProposeVariantArgs,
                _propose_variant,
                mutates=True,
            ),
            PROPOSE_VARIANT.name,
            schema=_schema,
        )
    ]
