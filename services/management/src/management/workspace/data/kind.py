"""What the data Workspace is to the platform (``kinds``)."""

from logos_dataset.phases import PLAN as DATA_PLAN

from management.workspace.data import review
from management.workspace.data.agent import agent_toolkit, hanging_of
from management.workspace.data.agent import phase_access as data_phases
from management.workspace.data.files import listed as data_files
from management.workspace.data.jobs import held
from management.workspace.data.jobs import min_cell_of as data_min_cell
from management.workspace.data.jobs import mine_at as data_mine
from management.workspace.data.jobs import readiness_level as data_readiness
from management.workspace.data.jobs import rows_at as data_rows
from management.workspace.data.lifecycle import datasets_read
from management.workspace.data.lifecycle_routes import prepare_completion
from management.workspace.data.phase_hooks import entered as data_entered
from management.workspace.data.phase_hooks import restarted as data_restarted
from management.workspace.data.reading import analysed, filed, gathered
from management.workspace.data.routes import checked
from management.workspace.data.run_files import begin, choose
from management.workspace.data.sandbox import INSTRUCTIONS, OPEN_INSTRUCTIONS, data_sandbox
from management.workspace.data.service import stale_after_defaults as data_stale_after_defaults
from management.workspace.data.store import facts_of as data_facts
from management.workspace.data.tools import data_toolkit
from management.workspace.kinds import ResultsOf, ReviewOf, RunFilesOf, SandboxOf, WorkspaceKind

KIND = WorkspaceKind(
    "data",
    data_toolkit,
    {"question": "data.handoff"},
    reads_datasets=True,
    run_opened=data_stale_after_defaults,
    plan=DATA_PLAN,
    phases=data_phases,
    results=ResultsOf(gathered, analysed, data_files, filed),
    facts=data_facts,
    readiness=data_readiness,
    mine=data_mine,
    rows=data_rows,
    min_cell=data_min_cell,
    entered=data_entered,
    restarted=data_restarted,
    prepare_completion=prepare_completion,
    tutor_tools=frozenset(
        {
            "read_input",
            "study_record",
            "data_findings",
            "data_coverage",
            "data_columns",
            "data_eda",
            "data_documents",
            "data_read_document",
            "data_search_document",
            "data_treatment_options",
            "read_review",
        }
    ),
    agent_tools=agent_toolkit,
    sandbox=SandboxOf(data_sandbox, INSTRUCTIONS, OPEN_INSTRUCTIONS),
    hanging=hanging_of,
    datasets=datasets_read,
    jobs=held,
    run_files=RunFilesOf(choose, begin, checked),
    review=ReviewOf(review.report, review.perform, review.task, review.recheck),
)
