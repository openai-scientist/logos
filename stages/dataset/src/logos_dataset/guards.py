"""Guards: a refusal that code can decide before the researcher is asked. A refused call is logged
as refused and never opens a question."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import current_workspace

from logos_dataset.tools.cleaning import WRITE_RECIPE_STEP, withdraw_refusal
from logos_dataset.tools.public import (
    IMPORT_PUBLIC_DATA,
    SEARCH_PUBLIC_DATA,
    import_refusal,
    search_refusal,
)
from logos_dataset.tools.question import DEFINE_OUTCOME, local_outcome_refusal, outcome_refusal
from logos_dataset.tools.sources import JOIN_PUBLIC_DATA, join_refusal


def join_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """A join on row numbering, on a key a table lacks, or with a validation source."""
    if action.name != JOIN_PUBLIC_DATA:
        return None
    ws = current_workspace()
    return join_refusal(ws.ctx, ws, args)[0]


def outcome_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """An invalid outcome proposal, or a Local Node that cannot screen it."""
    if action.name != DEFINE_OUTCOME:
        return None
    ws = current_workspace()
    return outcome_refusal(ws, args) or local_outcome_refusal(ws, args)


def public_data_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """A search the run may not make, or a candidate that is never downloaded (not open access,
    no file, above the size cap): refused before a closed licence asks the researcher."""
    if action.name == SEARCH_PUBLIC_DATA.name:
        return search_refusal(current_workspace(), args)
    if action.name == IMPORT_PUBLIC_DATA.name:
        return import_refusal(current_workspace(), args)[0]
    return None


def withdraw_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """A withdrawal of a step that is not in the recipe or that stands."""
    if action.name != WRITE_RECIPE_STEP.name:
        return None
    return withdraw_refusal(current_workspace(), args)


GUARDS = [join_guard, outcome_guard, public_data_guard, withdraw_guard]
