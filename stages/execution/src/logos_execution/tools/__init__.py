"""The tools of the Engineer's session. Each is a closure over the run's workspace: a tool reads and
writes what ``ws`` holds and nothing else, and one that returns a computation names its id with
``observe``. A round that explores offers the tools that need no confirmation rows; a round that
confirms offers the rest."""

from logos_engine import Tool, note_tool
from logos_engine.harness import Workspace
from logos_engine.harness.project import project_tools

from logos_execution import tree
from logos_execution.tools.acceptance import accept_claim_tool
from logos_execution.tools.analysis import deviate_tool, post_hoc_tool
from logos_execution.tools.analyze import analyze_tool, run_locked_tool
from logos_execution.tools.ask import ask_researcher_tool
from logos_execution.tools.choose import choose_findings_tool
from logos_execution.tools.describe import describe_tool, diagnose_tool
from logos_execution.tools.finding import record_finding_tool
from logos_execution.tools.interpret import interpret_tool
from logos_execution.tools.look import (
    diagnostics_tool,
    evidence_state_tool,
    power_tool,
    read_object_tool,
    recompute_tool,
)
from logos_execution.tools.redesign import redesign_tool
from logos_execution.tools.unseal import unseal_tool


def session_tools(ws: Workspace) -> list[Tool]:
    """The tools of this round's session."""
    common = [
        read_object_tool(ws),
        analyze_tool(ws),
        ask_researcher_tool(ws),
        *project_tools(),
        note_tool(),
    ]
    if tree.explore_round(ws):
        return [*common, describe_tool(ws), diagnose_tool(ws), choose_findings_tool(ws)]
    return [
        *common,
        run_locked_tool(ws),
        unseal_tool(ws),
        recompute_tool(ws),
        diagnostics_tool(ws),
        power_tool(ws),
        evidence_state_tool(ws),
        post_hoc_tool(ws),
        redesign_tool(ws),
        deviate_tool(ws),
        interpret_tool(ws),
        record_finding_tool(ws),
        accept_claim_tool(ws),
    ]
