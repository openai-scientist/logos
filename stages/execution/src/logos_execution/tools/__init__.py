"""The agent tools of the execution engine. Every tool uses an action of the catalogue, except
``interpret``, ``grow_tree``, ``choose_findings``, the approach search and ``accept_claim``, whose
actions the engine declares."""

from logos_contract.actions import ActionType
from logos_engine.harness import HarnessTool

from logos_execution.tools.acceptance import ACTIONS as ACCEPTANCE_ACTIONS
from logos_execution.tools.acceptance import acceptance_tools
from logos_execution.tools.analysis import analysis_tools
from logos_execution.tools.choose import ACTIONS as CHOOSE_ACTIONS
from logos_execution.tools.choose import choose_tools
from logos_execution.tools.grow import ACTIONS as GROW_ACTIONS
from logos_execution.tools.grow import grow_tools
from logos_execution.tools.interpret import INTERPRET, interpret_tools
from logos_execution.tools.redesign import redesign_tools
from logos_execution.tools.search import ACTIONS as SEARCH_ACTIONS
from logos_execution.tools.search import search_tools
from logos_execution.tools.unseal import unseal_tools

ACTIONS: dict[str, ActionType] = {
    INTERPRET.name: INTERPRET,
    **ACCEPTANCE_ACTIONS,
    **CHOOSE_ACTIONS,
    **GROW_ACTIONS,
    **SEARCH_ACTIONS,
}


def engineer_tools() -> list[HarnessTool]:
    return [
        *search_tools(),
        *unseal_tools(),
        *analysis_tools(),
        *interpret_tools(),
        *redesign_tools(),
        *grow_tools(),
        *choose_tools(),
        *acceptance_tools(),
    ]
