"""The agent tools of the execution engine. Every tool uses an action of the catalogue, except
``interpret``, whose action the engine declares."""

from logos_contract.actions import ActionType
from logos_engine.harness import HarnessTool

from logos_execution.tools.analysis import analysis_tools
from logos_execution.tools.dominance import dominance_tools
from logos_execution.tools.exploration import exploration_tools
from logos_execution.tools.interpret import INTERPRET, interpret_tools
from logos_execution.tools.redesign import redesign_tools
from logos_execution.tools.unseal import unseal_tools

ACTIONS: dict[str, ActionType] = {INTERPRET.name: INTERPRET}


def engineer_tools() -> list[HarnessTool]:
    return [
        *unseal_tools(),
        *exploration_tools(),
        *dominance_tools(),
        *analysis_tools(),
        *interpret_tools(),
        *redesign_tools(),
    ]
