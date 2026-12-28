"""What the question Workspace is to the platform (``kinds``)."""

from logos_question.phases import PLAN as QUESTION_PLAN

from management.workspace.kinds import ResultsOf, ReviewOf, WorkspaceKind
from management.workspace.question import review
from management.workspace.question.agent import phase_access as question_phases
from management.workspace.question.agent import question_toolkit
from management.workspace.question.expectations import counted as question_counted
from management.workspace.question.follow import data_published as question_follows
from management.workspace.question.phase_hooks import entered as question_entered
from management.workspace.question.phase_hooks import finish_refused as question_refused
from management.workspace.question.phase_hooks import handing_on
from management.workspace.question.phase_hooks import received as question_received
from management.workspace.question.phase_hooks import restarted as question_restarted
from management.workspace.question.reading import analysed as question_analysed
from management.workspace.question.reading import filed as question_filed
from management.workspace.question.reading import gathered as question_gathered
from management.workspace.question.results import listed as question_files
from management.workspace.question.routes import prepare_completion
from management.workspace.question.store import handoff_current as question_handoff_current
from management.workspace.question.store import read_pinned as question_read_pinned

KIND = WorkspaceKind(
    "question",
    question_toolkit,
    {"design": "question.handed"},
    context=True,
    phases=question_phases,
    plan=QUESTION_PLAN,
    handoff_current=question_handoff_current,
    counted=question_counted,
    read_pinned=question_read_pinned,
    results=ResultsOf(question_gathered, question_analysed, question_files, question_filed),
    entered=question_entered,
    received=question_received,
    restarted=question_restarted,
    finish_refused=question_refused,
    data_published=question_follows,
    prepare_completion=prepare_completion,
    review_gates_completion=True,
    handing_on=handing_on,
    review=ReviewOf(review.report, review.perform, review.task, review.recheck, review.current),
    tutor_tools=frozenset(
        {
            "read_input",
            "question_read_papers",
            "question_review_work",
            "context_index",
            "context_read",
            "context_search",
            "read_review",
        }
    ),
)
