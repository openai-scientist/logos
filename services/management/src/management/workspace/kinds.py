"""The kinds of Workspace and what each can do, declared once: the kernel reads a kind's
capabilities here instead of branching on its name.

A ``WorkspaceKind`` says which tools its agent has, what it hands on to which other kind (the
object a link carries, approved by the project's manager as every link is), and whether it reads
dataset versions, so that what it reads may reach the model when the dataset's level allows it.
Each Workspace fills its own in ``<kind>/kind.py`` and ``every_kind`` registers them.
A field is added when a second kind needs it, or when the kernel would otherwise import a kind."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from sqlalchemy import select

from management.workspace.models import Workspace

#: Every kind of Workspace a project may hold.
Kind = Literal["data", "question", "design", "execution", "explore", "writing"]
NAMES: tuple[str, ...] = get_args(Kind)
#: the kinds a study is made in, in the order the work goes through them
MAKING: tuple[str, ...] = ("data", "question", "design", "execution")


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResultsOf:
    """How a kind gives its results. ``gather(app_state, workspace, actor, wait)`` gives
    ``{"phases": {phase: {"ran": [...], "parts": [{key, section, data}]}}, "overview": {...}}``,
    or the phases alone with ``working`` true when the rest is not made within ``wait`` seconds;
    ``analysis(app_state, workspace, actor, key)`` one analysis of them, or None;
    ``files()`` what a person can take away, and ``file(app_state, workspace, actor, name,
    results)`` the bytes of one."""

    gather: Callable[..., Any]
    analysis: Callable[..., Any]
    files: Callable[[], list[dict[str, Any]]]
    file: Callable[..., Any]


@dataclass(frozen=True)
class ReviewOf:
    """The independent review of a kind, which ``review`` runs and reports. ``report(db,
    workspace)`` gives the latest one, None before any: its ``state``, its ``points``
    (``logos_data.review.Point``), what more of each its agent reads (``detail``, by id), and
    whatever else the kind says of it;
    ``answer(context, actor, workspace, given, on)`` records the answer to one point
    (``review.answer_tool``) and gives what that adds to the result;
    ``perform(app_state, workspace, user_id, by)`` runs one and gives its critique;
    ``current(db, workspace)`` says whether the review already reads this version, None for a kind
    that leaves it to its critic."""

    report: Callable[..., Any]
    answer: Callable[..., Any]
    perform: Callable[..., Any] | None = None
    current: Callable[..., Any] | None = None


@dataclass
class Chosen:
    """The files of a Run, checked: the primary one, the latest revision of a Workspace already
    opened, each version described, the specs its revision keeps and the measured
    combination."""

    primary: Any = None
    opened: Any = None
    described: list[dict[str, Any]] = field(default_factory=list)
    specs: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] | None = None


@dataclass(frozen=True)
class RunFilesOf:
    """How a kind whose Runs are started on dataset files takes them. ``choose(app_state, db,
    project_id, workspace, body, primary)`` checks what ``body`` (``runs_routes.RunStart``) names,
    before anything opens, and gives a ``Chosen``; ``begin(app_state, db, principal, workspace,
    chosen, body)`` starts the work on them once the Run is open and gives what it started;
    ``checked(app_state, db, workspace_id)`` says whether the check suite ran or runs."""

    choose: Callable[..., Any]
    begin: Callable[..., Any]
    checked: Callable[..., Any]


@dataclass(frozen=True)
class SandboxOf:
    """Where the agent of a kind runs code. ``make(context)`` gives the box a
    runtime is built with; ``instructions`` is what the agent is told of it, and
    ``open_instructions`` the same where the model may see the data (``exposure.OPEN``)."""

    make: Callable[..., Any]
    instructions: str
    open_instructions: str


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
    #: its agent opens each turn on the context manifest (``context``) and searches the documents
    #: with ``context_search``
    context: bool = False
    #: how the platform reaches its record for its phases (``plan``): ``phases(app_state,
    #: workspace, actor)`` gives a ``phases.PhaseAccess``; the platform's phase service serves
    #: the progress, the moves and the agent's phase text from it
    phases: Callable[..., Any] | None = None
    #: its phases, declared on the shared engine (``logos_data.phase_plan.PhasePlan``): the
    #: kernel reads its criteria, readiness and moves from it; None: the kind has none yet
    plan: Any = None
    #: what a Workspace downstream reads of this one when no package of it is frozen yet:
    #: ``facts(db, workspace, until)``, built by this kind (the target never reads its record)
    facts: Callable[..., Any] | None = None
    #: the level of readiness of what it hands on: ``readiness(app_state, workspace, actor)``
    readiness: Callable[..., Any] | None = None
    #: how its agent reads the data handoff it pinned (``read_input``): ``read_pinned(db,
    #: workspace, object_id, version, topic, query, cursor)`` gives the facts on ``topic``, or
    #: None to read the publication as any object
    read_pinned: Callable[..., Any] | None = None
    #: what its agent reads of a research package it pinned (``read_input``): ``read_package(db,
    #: workspace, object_id, version)``; the package itself holds more than a model may be sent
    read_package: Callable[..., Any] | None = None
    #: what each of its phases ran and gathered, and what it adds up to (``results``)
    results: ResultsOf | None = None
    #: a Workspace downstream analyses this one's pinned rows with its methods: ``mine(app_state,
    #: workspace_id, version, method, columns, actor)`` gives what it found and the lines to keep
    mine: Callable[..., Any] | None = None
    #: the same rows, for code a Workspace downstream writes: ``rows(app_state, workspace_id,
    #: version, columns, comparisons, actor)`` gives the table, its outcome and the looks to keep
    rows: Callable[..., Any] | None = None
    #: the fewest rows a figure made from those rows may rest on: ``min_cell(app_state, db,
    #: workspace_id)``, the rule of the Workspace that holds them
    min_cell: Callable[..., Any] | None = None
    #: reads the column names of the project nobody read, before any model works on them, and gives
    #: what its assistant says of it: ``read_names(app_state, project_id, user_id, workspace=)``
    read_names: Callable[..., Any] | None = None
    handoff_current: Callable[..., Any] | None = None
    prepare_completion: Callable[..., Any] | None = None
    #: a completed Run hands on only through the kind's completion, and a review somebody asks for
    #: in it spends a round of the Run (``review``)
    completes_by_handoff: bool = False
    review: ReviewOf | None = None
    #: what the kind starts once a phase is entered: ``entered(app_state, workspace_id,
    #: user_id, phase)``, run after the move is written (work that may begin early)
    entered: Callable[..., Any] | None = None
    #: what the kind starts once a link into it is accepted: ``received(app_state,
    #: workspace_id, user_id)``, run after the inputs are pinned
    received: Callable[..., Any] | None = None
    #: what follows a refused hand-on: ``finish_refused(app_state, workspace_id, user_id,
    #: error)``, which may start the assistant on what is missing; the refusal stands
    finish_refused: Callable[..., Any] | None = None
    #: who it waits for, where only the kind knows: ``stands(app_state, db, workspace)`` gives a
    #: ``waiting.Stand`` or None (``waiting``)
    stands: Callable[..., Any] | None = None
    #: what goes on once a turn of its agent ends: the same call as ``received``
    turn_ended: Callable[..., Any] | None = None
    #: what it does once a data Workspace of its Study published: ``data_published(app_state,
    #: workspace_id, user_id)``, run after the version is written
    data_published: Callable[..., Any] | None = None
    #: what it starts again after a restart of the server cut it off: ``restarted(app_state,
    #: workspace, rows)``, ``rows`` the starts of the jobs lost, each ended on the record already
    #: (``continuity.JOBS``)
    restarted: Callable[..., Any] | None = None
    #: what a new Run of it changes in what came before: ``run_opened(db, app_state, workspace,
    #: before, after, run_id)``, ``before`` and ``after`` the configuration of the Run before and
    #: of this one, in the transaction that opens it
    run_opened: Callable[..., Any] | None = None
    instructions: str = ""
    #: what code counted in the open Run of the work a researcher may say they expect:
    #: ``counted(db, workspace)``, by setting of the catalogue
    counted: Callable[..., Any] | None = None
    #: the tools the researcher's tutor may use (``tutor``): only tools that write nothing; any
    #: other tool of the kind is withheld from it. Empty: the kind offers no tutor
    tutor_tools: frozenset[str] = frozenset()
    #: what its tutor is told of the object open on the researcher's screen: ``on_screen(db,
    #: workspace, object_id)`` gives the lines (``tutor.screen_text``)
    on_screen: Callable[..., Any] | None = None
    #: more tools of its agent and its tutor, the same call as ``toolkit``; like its sandbox, they
    #: go with its own toolkit only, not with one app.state sets
    agent_tools: Callable[[Any], list[Any]] | None = None
    sandbox: SandboxOf | None = None
    #: with ``agent_tools``, the settle hook of its assistant's turn: ``hanging(app_state,
    #: workspace_id, actor, phase, until)``, what is left when the model answered
    hanging: Callable[..., Any] | None = None
    #: what is left in its last phase: ``handing_on(app_state, workspace_id)`` gives the check
    #: ``phases.going_on`` asks there
    handing_on: Callable[..., Any] | None = None
    #: what holds a tool of its assistant back, beside a question put off: ``holding(app_state,
    #: workspace_id, actor, phase, blocked)`` gives the check to ask instead of ``blocked``
    holding: Callable[..., Any] | None = None
    #: which of the pinned inputs a new Run works on: ``binds_run(db, workspace, inputs, runs,
    #: link_id)`` gives them with the Run's lineage; None: all of them
    binds_run: Callable[..., Any] | None = None
    #: the dataset files a Run of it may be started on; None: it reads what a link hands on
    run_files: RunFilesOf | None = None
    #: the dataset versions it reads by itself, beside its pinned inputs: ``datasets(db,
    #: workspace)``, each as ``runs.describe_version`` gives it
    datasets: Callable[..., Any] | None = None
    #: the ids of its jobs this process runs (``continuity.JOBS``): ``jobs(app_state)``
    jobs: Callable[[Any], Iterable[str]] | None = None
    #: what a reviewer reads of what it hands on (``links.preview``): ``preview(data)``
    preview: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    #: the results its screen shows that are worked out and never stored: ``worked_out(db,
    #: workspace)``, for ``show`` to check a number against
    worked_out: Callable[..., Any] | None = None


_registry: dict[str, WorkspaceKind] = {}


def register(given: Iterable[WorkspaceKind]) -> None:
    """Fill the registry with every kind, in the order of ``NAMES`` (``every_kind`` does, once)."""
    found = {k.name: k for k in given}
    assert list(found) == list(NAMES)
    _registry.update(found)


def registry() -> dict[str, WorkspaceKind]:
    """Every kind, by name. Each Workspace declares its own (``<kind>/kind.py``), so the kernel
    imports none."""
    if not _registry:
        raise RuntimeError(
            "No kind of Workspace is registered: import management.workspace.every_kind first"
        )
    return _registry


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


async def data_published(app_state, project_id, user_id) -> None:
    """Tell each Workspace of the Study that Data published: what follows is never a reason to
    lose the publication, so a failure is logged and the next turn there tries again."""

    async with app_state.session_factory() as db:
        found = list(await db.scalars(select(Workspace).where(Workspace.project_id == project_id)))
    for workspace in found:
        if (told := kind_of(workspace.kind).data_published) is None:
            continue
        try:
            await told(app_state, workspace.id, user_id)
        except Exception as error:  # noqa: BLE001 - never quotes study data
            logger.warning("a Workspace did not follow new data: %s", type(error).__name__)
