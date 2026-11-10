"""Guards: a refusal that code can decide before the researcher is asked."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionType
from logos_engine.harness import current_workspace

from logos_execution.tools.unseal import UNSEAL, unseal_refusal
from logos_execution.workspace import sealed


def unseal_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """The researcher is asked to open the results only when every item before it is met."""
    if action.name != UNSEAL.name:
        return None
    ws = current_workspace()
    return unseal_refusal(ws) if sealed(ws) else None


GUARDS = [unseal_guard]
