"""The kinds of Workspace and what each can do, declared once: the kernel reads a kind's
capabilities here instead of branching on its name.

A ``WorkspaceKind`` says which tools its agent has, what it hands on to which other kind (the
object a link carries, approved by the project's manager as every link is), and whether it reads
dataset versions, so that what it reads may reach the model when the dataset's level allows it.
A field is added when a second kind needs it, not before."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal, get_args

#: Every kind of Workspace a project may hold.
Kind = Literal["data", "question", "design", "execution", "explore", "writing"]
NAMES: tuple[str, ...] = get_args(Kind)


@dataclass(frozen=True)
class WorkspaceKind:
    name: str
    #: the tools of its agent beside the shared ones (``read_input``, ``ask_researcher``); None:
    #: the agent reads only
    toolkit: Callable[[Any], list[Any]] | None = None
    #: the kind of Workspace it hands on to -> the kind of object the link carries
    hands_to: Mapping[str, str] = field(default_factory=dict)
    #: it reads dataset versions: what it reads may reach the model when their level allows
    reads_datasets: bool = False
    #: its agent opens each turn on the context manifest (``context``) and reads further with
    #: ``context_index``, ``context_read`` and ``context_search``
    context: bool = False
    #: how the platform reaches its record for its phases (``plan``): ``phases(app_state,
    #: workspace, actor)`` gives a ``phases.PhaseAccess``; the platform's phase service serves
    #: the progress, the moves and the agent's phase text from it
    phases: Callable[..., Any] | None = None
    #: A turn can focus on a phase of its bound object, independently of Workspace progress.
    session_phase: Callable[..., Any] | None = None
    #: its phases, declared on the shared engine (``logos_data.phase_plan.PhasePlan``): the
    #: kernel reads its criteria, readiness and moves from it; None: the kind has none yet
    plan: Any = None
    #: whether even a complete forward move waits for the researcher's approval
    approve_phase_moves: bool = False
    #: what a Workspace downstream reads of this one when no package of it is frozen yet:
    #: ``facts(db, workspace, until)``, built by this kind (the target never reads its record)
    facts: Callable[..., Any] | None = None
    #: the level of readiness of what it hands on: ``readiness(app_state, workspace, actor)``
    readiness: Callable[..., Any] | None = None
    #: how its agent reads the data handoff it pinned (``read_input``): ``read_pinned(db,
    #: workspace, object_id, version, topic, query, cursor)`` gives the facts on ``topic``, or
    #: None to read the publication as any object
    read_pinned: Callable[..., Any] | None = None
    #: a Workspace downstream analyses this one's pinned rows with its methods: ``mine(app_state,
    #: workspace_id, version, method, columns, actor)`` gives what it found and the lines to keep
    mine: Callable[..., Any] | None = None
    #: the same rows, for code a Workspace downstream writes: ``rows(app_state, workspace_id,
    #: version, columns, comparisons, actor)`` gives the table, its outcome and the looks to keep
    rows: Callable[..., Any] | None = None
    #: the fewest rows a figure made from those rows may rest on: ``min_cell(app_state, db,
    #: workspace_id)``, the rule of the Workspace that holds them
    min_cell: Callable[..., Any] | None = None
    handoff_current: Callable[..., Any] | None = None
    prepare_completion: Callable[..., Any] | None = None
    #: a completed Run hands on only through the kind's completion, after its independent review
    #: (``final_review``: one round per Run, only open blockers stop it); False: the kind gates
    #: its review in a phase of its own (the data Workspace's Verify) and publishes as before
    review_gates_completion: bool = False
    #: what the kind starts once a phase is entered: ``entered(app_state, workspace_id,
    #: user_id, phase)``, run after the move is written (work that may begin early)
    entered: Callable[..., Any] | None = None
    #: what the kind starts once a link into it is accepted: ``received(app_state,
    #: workspace_id, user_id)``, run after the inputs are pinned
    received: Callable[..., Any] | None = None
    #: what goes on once a turn of its agent ends: the same call as ``received``
    turn_ended: Callable[..., Any] | None = None
    #: what a new Run of it changes in what came before: ``run_opened(db, app_state, workspace,
    #: before, after, run_id)``, ``before`` and ``after`` the configuration of the Run before and
    #: of this one, in the transaction that opens it
    run_opened: Callable[..., Any] | None = None
    instructions: str = ""
    session_instructions: str | None = None
    #: what code counted in the open Run of the work a researcher may say they expect:
    #: ``counted(db, workspace)``, by setting of the catalogue
    counted: Callable[..., Any] | None = None
    #: the tools the researcher's tutor may use (``tutor``): only tools that write nothing; any
    #: other tool of the kind is withheld from it. Empty: the kind offers no tutor
    tutor_tools: frozenset[str] = frozenset()


async def _data_completion(*args):
    from management.workspace.data.lifecycle_routes import prepare_completion

    return await prepare_completion(*args)


async def _question_completion(*args):
    from management.workspace.question.routes import prepare_completion

    return await prepare_completion(*args)


@cache
def registry() -> dict[str, WorkspaceKind]:
    """Every kind, by name. The adapters are read here, once, so the kernel imports no kind."""
    from logos_dataset.phases import PLAN as DATA_PLAN
    from logos_design.phases import PLAN as DESIGN_PLAN
    from logos_execution.phases import PLAN as EXECUTION_PLAN
    from logos_question.phases import PLAN as QUESTION_PLAN

    from management.workspace.data.agent import phase_access as data_phases
    from management.workspace.data.jobs import min_cell_of as data_min_cell
    from management.workspace.data.jobs import mine_at as data_mine
    from management.workspace.data.jobs import readiness_level as data_readiness
    from management.workspace.data.jobs import rows_at as data_rows
    from management.workspace.data.phase_hooks import entered as data_entered
    from management.workspace.data.service import stale_after_defaults as data_stale_after_defaults
    from management.workspace.data.store import facts_of as data_facts
    from management.workspace.data.tools import data_toolkit
    from management.workspace.design.agent import DESIGN_AGENT_INSTRUCTIONS
    from management.workspace.design.agent import phase_access as design_phases
    from management.workspace.design.assistant import phase_reader as design_phase
    from management.workspace.design.initiative import received as design_received
    from management.workspace.design.initiative import turn_ended as design_turn_ended
    from management.workspace.design.toolkit import DESIGN_INSTRUCTIONS, design_toolkit
    from management.workspace.execution.agent import EXECUTION_INSTRUCTIONS
    from management.workspace.execution.agent import phase_access as execution_phases
    from management.workspace.execution.initiative import go_on as execution_goes_on
    from management.workspace.execution.tools import execution_toolkit
    from management.workspace.question.agent import phase_access as question_phases
    from management.workspace.question.agent import question_toolkit
    from management.workspace.question.expectations import counted as question_counted
    from management.workspace.question.phase_hooks import entered as question_entered
    from management.workspace.question.store import handoff_current as question_handoff_current
    from management.workspace.question.store import read_pinned as question_read_pinned

    kinds = [
        WorkspaceKind(
            "data",
            data_toolkit,
            {"question": "data.handoff"},
            reads_datasets=True,
            run_opened=data_stale_after_defaults,
            plan=DATA_PLAN,
            phases=data_phases,
            facts=data_facts,
            readiness=data_readiness,
            mine=data_mine,
            rows=data_rows,
            min_cell=data_min_cell,
            entered=data_entered,
            prepare_completion=_data_completion,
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
        ),
        WorkspaceKind(
            "question",
            question_toolkit,
            {"design": "question.handed"},
            context=True,
            phases=question_phases,
            plan=QUESTION_PLAN,
            handoff_current=question_handoff_current,
            counted=question_counted,
            read_pinned=question_read_pinned,
            entered=question_entered,
            prepare_completion=_question_completion,
            review_gates_completion=True,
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
        ),
        WorkspaceKind(
            "design",
            design_toolkit,
            {"execution": "design.handed"},
            plan=DESIGN_PLAN,
            phases=design_phases,
            approve_phase_moves=True,
            session_phase=design_phase,
            received=design_received,
            turn_ended=design_turn_ended,
            instructions=DESIGN_AGENT_INSTRUCTIONS,
            session_instructions=DESIGN_INSTRUCTIONS,
        ),
        WorkspaceKind(
            "execution",
            execution_toolkit,
            {"writing": "execution.package"},
            plan=EXECUTION_PLAN,
            phases=execution_phases,
            received=execution_goes_on,
            turn_ended=execution_goes_on,
            instructions=EXECUTION_INSTRUCTIONS,
        ),
        WorkspaceKind("explore", hands_to={"question": "explore.nomination"}),
        # the paper is written from the package Execution froze (``workspace/writing``)
        WorkspaceKind("writing"),
    ]
    assert [k.name for k in kinds] == list(NAMES)
    return {k.name: k for k in kinds}


def kind_of(name: str) -> WorkspaceKind:
    return registry()[name]


def links() -> dict[tuple[str, str], str]:
    """(source kind, target kind) -> the kind of object a link between them hands on."""
    return {
        (k.name, target): carried
        for k in registry().values()
        for target, carried in k.hands_to.items()
    }


def toolkits() -> dict[str, Callable[[Any], list[Any]]]:
    return {k.name: k.toolkit for k in registry().values() if k.toolkit is not None}
