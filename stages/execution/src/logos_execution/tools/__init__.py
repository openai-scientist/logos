"""The agent tools of the execution engine. The engine declares no action of its own: every tool
uses an action of the catalogue."""

from logos_contract.actions import ActionType
from logos_engine.harness import HarnessTool

from logos_execution.tools.analysis import analysis_tools
from logos_execution.tools.dominance import dominance_tools
from logos_execution.tools.exploration import exploration_tools
from logos_execution.tools.unseal import unseal_tools

ACTIONS: dict[str, ActionType] = {}


def engineer_tools() -> list[HarnessTool]:
    return [*unseal_tools(), *exploration_tools(), *dominance_tools(), *analysis_tools()]
