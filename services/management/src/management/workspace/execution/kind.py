"""What the execution Workspace is to the platform (``kinds``)."""

from logos_execution.phases import PLAN as EXECUTION_PLAN

from management.workspace.execution import critic
from management.workspace.execution.agent import EXECUTION_INSTRUCTIONS
from management.workspace.execution.agent import phase_access as execution_phases
from management.workspace.execution.initiative import go_on as execution_goes_on
from management.workspace.execution.initiative import restarted as execution_restarted
from management.workspace.execution.initiative import stands as execution_stands
from management.workspace.execution.reading import analysed as execution_analysed
from management.workspace.execution.reading import filed as execution_filed
from management.workspace.execution.reading import gathered as execution_gathered
from management.workspace.execution.results import listed as execution_files
from management.workspace.execution.service import handed_on, held, run_binding, worked_out
from management.workspace.execution.tools import execution_toolkit
from management.workspace.kinds import ResultsOf, ReviewOf, WorkspaceKind

KIND = WorkspaceKind(
    "execution",
    execution_toolkit,
    {"writing": "execution.package"},
    plan=EXECUTION_PLAN,
    review=ReviewOf(critic.report, critic.answer),
    phases=execution_phases,
    results=ResultsOf(execution_gathered, execution_analysed, execution_files, execution_filed),
    received=execution_goes_on,
    binds_run=run_binding,
    restarted=execution_restarted,
    stands=execution_stands,
    turn_ended=execution_goes_on,
    instructions=EXECUTION_INSTRUCTIONS,
    jobs=held,
    worked_out=worked_out,
    preview=handed_on,
)
