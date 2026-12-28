"""What the design Workspace is to the platform (``kinds``)."""

from logos_design.phases import PLAN as DESIGN_PLAN

from management.workspace.design import critic
from management.workspace.design.agent import DESIGN_AGENT_INSTRUCTIONS, on_screen
from management.workspace.design.agent import phase_access as design_phases
from management.workspace.design.follow import data_published as design_data_published
from management.workspace.design.hand_on import preview
from management.workspace.design.initiative import entered as design_entered
from management.workspace.design.initiative import received as design_received
from management.workspace.design.initiative import restarted as design_restarted
from management.workspace.design.initiative import stands as design_stands
from management.workspace.design.initiative import turn_ended as design_turn_ended
from management.workspace.design.reading import analysed as design_analysed
from management.workspace.design.reading import filed as design_filed
from management.workspace.design.reading import gathered as design_gathered
from management.workspace.design.results import listed as design_files
from management.workspace.design.run import held
from management.workspace.design.toolkit import answer, design_toolkit
from management.workspace.kinds import ResultsOf, ReviewOf, WorkspaceKind

KIND = WorkspaceKind(
    "design",
    design_toolkit,
    {"execution": "design.handed"},
    plan=DESIGN_PLAN,
    phases=design_phases,
    review=ReviewOf(critic.report, answer),
    results=ResultsOf(design_gathered, design_analysed, design_files, design_filed),
    entered=design_entered,
    received=design_received,
    restarted=design_restarted,
    stands=design_stands,
    turn_ended=design_turn_ended,
    data_published=design_data_published,
    instructions=DESIGN_AGENT_INSTRUCTIONS,
    jobs=held,
    preview=preview,
    tutor_tools=frozenset({"read_input", "design_inputs", "design_read", "read_review"}),
    on_screen=on_screen,
)
