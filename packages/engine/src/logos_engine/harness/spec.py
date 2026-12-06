"""A stage declared as a ``HarnessSpec`` runs as an ordinary ``EngineSpec``: a ``work`` step that
repairs the contract and a ``review`` step that reviews the result and writes the hand-off."""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from logos_contract import Phase
from logos_contract.actions import CATALOGUE, ActionGroup, ActionType
from logos_contract.artifacts import (
    STATED_LIMITS_FILE,
    InfoTier,
    Signal,
    SignalKind,
    SignalRefs,
    SignalSeverity,
    StatedLimit,
    signal_id,
)
from logos_contract.base import ContractModel, Severity
from pydantic import BaseModel, Field, create_model

from ..budget import StageCapReached
from ..context import Answer, AskOption, RunContext
from ..spec import EngineSpec, OutputValue, SpecError, Step, StepResult
from . import requests
from .account import writer as account_writer
from .actions import NOT_APPROVED, ActionPipeline, DecisionEntry, Guard, Outcome, answer_logger
from .agent_question import COMMITMENTS, question_tool
from .agent_question import TOOL as AGENT_QUESTION_TOOL
from .calls import Budgets, CallSpec
from .checkpoint import Checkpoint
from .contract import Actor, ContractItem, ContractOutcome, ItemState, Workspace
from .derive import Derivations, Derive, check_derives
from .guard import no_fix
from .journal import SNAPSHOT, HarnessState, Journal, new_pass, recover_checkpoint
from .loop import (
    BUILTIN_TOOLS,
    LIMITS,
    HarnessTool,
    action_of,
    agent_tools,
    current_tools,
    settled_refresh,
    work,
)
from .permissions import owed_request, policy_for
from .questions import Question
from .requests import CATEGORY as REQUEST_CATEGORY
from .review import (
    REVIEWERS_FAILED,
    HarnessFinding,
    Reviewer,
    Revision,
    outcome_of,
    return_blocking,
    review_before,
    review_loop,
    review_not_done,
    review_words,
    reviewed_record,
    stable_findings,
    wire_findings,
)
from .schedule import Unit, chain
from .signals import SIGNALS, add_signal, drop_signal
from .stage_review import (
    AGENT_CHANGES_SHOWN,
    DECIDED_SHOWN,
    NOTE_REPLY,
    ask_stage_review,
    asks_at_the_end,
    collapse_earlier,
)
from .timing import span

logger = logging.getLogger("logos_engine.harness")

#: The workspace object an upstream hand-off's ledger lines are kept in (``research_ledger``).
RESEARCH_LEDGER = "research_ledger"


#: The most decided lines and the most review challenge lines an ask shows; the rest stay in the
#: report of the stage, which the last line of the ask points to. A line counts as shown once.
ASK_DECIDED_SHOWN, ASK_REVIEW_SHOWN = 3, 2
_MORE_IN_REPORT = {
    "en": "See {n} more items in the report of this stage",
    "vi": "Xem thêm {n} mục trong báo cáo của bước này",
}


def _more_line(hidden: int, language: str) -> str:
    return _MORE_IN_REPORT["vi" if language == "vi" else "en"].format(n=hidden)


def capped_lines(lines: Sequence[str], shown: int, hidden_extra: int, language: str) -> list[str]:
    """``lines`` cut to ``shown``, then one line that counts what the ask leaves to the report of
    the stage (the cut lines and ``hidden_extra``); no line when nothing is left out."""
    left_out = max(len(lines) - shown, 0) + hidden_extra
    kept = list(lines[:shown])
    return [*kept, f"- {_more_line(left_out, language)}"] if left_out else kept


def challenge_block(found: Sequence[tuple[bool, str]], language: str) -> str:
    """The challenges of the review as the question shows them: the opening line, then every
    challenge still standing (the agent changed no record for it) whole, then the settled ones cut
    to ``ASK_REVIEW_SHOWN``. A finding that is still open is never cut from what is shown or
    kept."""
    if not found:
        return ""
    standing = [line for settled, line in found[1:] if not settled]
    settled = [line for settled, line in found[1:] if settled]
    return "\n".join(
        [found[0][1], *standing, *capped_lines(settled, ASK_REVIEW_SHOWN, 0, language)]
    )


def _unshown_decided(ws: Workspace, journal: Any, engine_key: str) -> list[str]:
    """The lines an earlier stage carried (``NOTE_REPLY`` of the ledger) and the lines this stage
    decided that no gate showed yet; they count as shown from now on. What an earlier stage left
    of the requests is one line for that stage."""
    shown_ids = list(ws.get(AGENT_CHANGES_SHOWN) or [])
    carried = [
        e
        for e in ws.get(RESEARCH_LEDGER) or []
        if e.get("subject") == NOTE_REPLY and e.get("id") not in shown_ids
    ]
    seen = set(ws.get(DECIDED_SHOWN) or [])
    own = [x for x in journal.state.decided if x not in seen]
    earlier = collapse_earlier(
        [(e["value"], str(e.get("stage") or "")) for e in carried], engine_key
    )
    lines = [*earlier, *(x for x in own if x not in {e["value"] for e in carried})]
    if carried:
        ws.put(AGENT_CHANGES_SHOWN, [*shown_ids, *(e["id"] for e in carried)], Actor.code)
    if own:
        ws.put(DECIDED_SHOWN, sorted(seen | set(own)), Actor.code)
    return lines


WORK = "work"
REVIEW = "review"
#: The ``refs.object`` of the ``stage_gap`` signal of a stage that ended without what the next
#: stage needs. The Platform writes its own on the same object, so the ledger keeps one.
NEXT_STAGE_INPUT = "next_stage_input"
#: The workspace key that holds the reviewed action whose challenges an answer changed a record
#: of, so the action goes back to the agent once and its guards judge the changed version.
CHANGED_BY_ANSWER = "challenges_changed"
ANSWERED_CHANGE = (
    "Your answers to the challenges changed a decision record, so the researcher was not asked "
    "and did not refuse. Bring what follows from the change up to date, then call again."
)
PINNED = ActionGroup.pinned
REVIEW_OFF = "the independent review was switched off for this run"
REVIEWERS_OFF = "every reviewer of this stage is switched off"


class HarnessSettings(BaseModel):
    """Settings every harness engine has, merged into the engine's own settings model."""

    #: The share of the stage token budget one contract item may spend before it goes to the
    #: researcher. The default is the whole budget: the researcher's ceiling is the run's, and the
    #: agent decides how much of it a task needs. A lower share is a cap on research.
    item_budget_share: float = Field(1.0, gt=0, le=1)
    #: The share of the stage token budget one open request of the researcher adds to the budget
    #: of the revision that answers it, on top of ``item_budget_share``.
    revise_request_share: float = Field(0.04, ge=0, le=1)
    #: The most share of the stage token budget a revision may spend, whatever the requests.
    revise_budget_cap: float = Field(1.0, gt=0, le=1)
    #: The most repair tasks one contract item gets before it goes to the researcher.
    item_max_attempts: int = Field(3, ge=1)
    #: The most rounds of the independent review.
    review_max_rounds: int = Field(2, ge=1)
    #: The most times the researcher may send a stage back with a note at its end. After that a
    #: note stays an open gap and the run goes on. Zero keeps every note as a gap.
    stage_review_max_rounds: int = Field(2, ge=0)
    #: The most turns a reviewer may spend reading stored records before it answers; ``None`` sets
    #: no cap (the run budget ends it), 0 turns off reading, so a review is one call.
    review_read_turns: int | None = Field(None, ge=0)
    #: Whether the independent review runs. Off, the run records that it was not reviewed.
    review_enabled: bool = True
    #: Whether a red contract item or a blocking review finding gets repair tasks. Off, the item
    #: stays as the prelude and the tools left it and the hand-off names the gap.
    repair_enabled: bool = True
    #: The most characters of the agent's note, or of what a check found missing, that a
    #: question shows the researcher when a step could not finish.
    note_limit: int = Field(160, ge=40)
    #: The most characters of the call, in words, that a question shows the researcher.
    content_limit: int = Field(300, ge=100)
    #: The seconds a question in the researcher's language may take to be rewritten, before the
    #: question's length adds to it, and the most it may reach. A rewrite that runs out of time
    #: falls back to a translation of the frame alone, which gets half of the base.
    localize_timeout_s: float = Field(60, gt=0)
    #: The seconds added for each 1000 characters of the question.
    localize_timeout_per_kchar_s: float = Field(20, ge=0)
    localize_timeout_max_s: float = Field(180, gt=0)
    #: The most turns of one repair task of an outcome (a group of contract items); below it, the
    #: task gets the spec's turns of one item for each red item of the group. ``None``: no cap.
    outcome_max_turns: int | None = Field(None, ge=1)
    #: The context window of the stage model, in tokens. Set, an agent task folds its old turns
    #: into a summary when its prompt passes ``compact_at`` of it; ``None`` never folds.
    context_window_tokens: int | None = Field(None, ge=1)
    #: The share of the window the prompt may reach before the old turns are folded.
    compact_at: float = Field(0.6, gt=0, le=1)
    #: The last turns a compaction keeps as they are.
    compact_keep_turns: int = Field(4, ge=1)
    #: The most of the stage token budget one outcome may spend; below it, an outcome may spend
    #: ``item_budget_share`` for each of its items.
    outcome_budget_share: float = Field(1.0, gt=0, le=1)
    #: How many units of work run at once. 1 runs them one at a time in the declared order; above
    #: it, independent units of the prelude, derived objects, calls by code of items on different
    #: objects and the reads of one agent turn run together.
    concurrency: int = Field(1, ge=1, le=8)
    #: Whether the stage's declared ``Budgets`` are enforced: the stage ends its repairs past
    #: ``stage_s`` of active time, a task ends after ``task_s``, a call gets ``call_s``.
    enforce_budgets: bool = False
    #: Whether code puts right an argument that differs from exactly one allowed value only in
    #: case or spaces, instead of refusing the call.
    normalize_arguments: bool = True
    #: Whether the answer of a tool call carries the contract items the call changed.
    push_progress: bool = True
    #: Whether the task after one that ended on its turns, its time or for want of progress
    #: starts from what that task left (what it wrote, the calls refused, its last words, the
    #: items still red) instead of from the beginning.
    continue_tasks: bool = False
    #: Whether a task that ended for want of progress is continued too; off, only a task that
    #: ended on its turns or its time is, since a task that went round in a circle should start
    #: again, not repeat what it did.
    continue_on_no_progress: bool = True


@dataclass(frozen=True)
class HarnessSpec:
    engine_key: str
    version: str
    contract: Sequence[ContractItem]
    #: The code that runs before the repairs: a function runs after the one before it, a
    #: ``schedule.Unit`` runs by its own reads, writes and ``after``.
    prelude: Sequence[Callable[[RunContext, Workspace], None] | Unit]
    tools: Sequence[HarnessTool]
    actions: Mapping[str, ActionType]
    guards: Sequence[Guard]
    reviewers: Sequence[Reviewer]
    system_prompt: str
    handoff: tuple[str, str]  # artifact name, schema id
    build_handoff: Callable[[Workspace], ContractModel | OutputValue]
    input_schemas: Sequence[str] = ()
    #: The inputs without which the stage cannot start; the Platform checks them when it
    #: accepts the stage before this one.
    required_input_schemas: Sequence[str] = ()
    #: The inputs read from the stage before this one, when there is one; the Platform checks them
    #: when it accepts that stage.
    reads_from_previous: Sequence[str] = ()
    settings_model: type[BaseModel] | None = None
    #: The activity events the stage emits itself, beside those of the harness.
    activity_types: Sequence[str] = ()
    #: The most turns of one repair task of a contract item; ``None``: no cap. A task then ends
    #: when the agent finishes, when the run budget is spent, or by the guards against a loop
    #: (the same call repeated, the same answer refused again and again).
    repair_turns: int | None = None
    #: Workspace objects an agent cannot read: ``read_object`` answers as if they did not exist and
    #: no list of object names shows them. Code reads them with ``Workspace.get``.
    hidden: frozenset[str] = frozenset()
    #: What an agent is shown of an object in place of its stored value (object name to a function
    #: of the workspace and the value), by ``read_object`` and by the value in a repair task. Code
    #: reads the stored value with ``Workspace.get``.
    agent_views: Mapping[str, Callable[[Workspace, Any], Any]] = field(default_factory=dict)
    #: An agent reads only the objects that have a view: a new object stays unreadable until the
    #: stage says what of it a model may see.
    views_only: bool = False
    #: The workspace object the reviewers judge, and how a blocking finding is repaired (it
    #: returns the fields it changed). Both are needed when ``reviewers`` is not empty.
    review_object: str = ""
    fix: Callable[[RunContext, Workspace, list[HarnessFinding]], Awaitable[set[str]]] | None = None
    #: Extra artifacts (file name, schema id, builder) the review step writes after the hand-off.
    #: A builder that returns ``None`` writes nothing: that artifact does not exist for this run.
    #: A builder returns a contract model, or text, bytes, a dict or a list written as they are.
    outputs: Sequence[tuple[str, str, Callable[[Workspace], Any]]] = ()
    #: The words of each question about an action (action name to checkpoint). An action without
    #: one is shown as its name and arguments.
    checkpoints: Mapping[str, Checkpoint] = field(default_factory=dict)
    researcher_decisions: frozenset[str] = frozenset()
    #: Pinned action name to the workspace object it commits. Before the pipeline asks about such
    #: an action, the reviewers judge the current version of that object once, with no fix, and the
    #: confirmed findings join the question. Needs ``reviewers``.
    reviewed_actions: Mapping[str, str] = field(default_factory=dict)
    #: The first time a reviewed action is called on a version with a confirmed blocking finding
    #: and a review round is left, the agent gets the findings instead of the researcher a question.
    repair_before_ask: bool = False
    #: The decision records the reviewers are shown (those of the stage and of the objects it was
    #: built on). Set, a confirmed finding names one and is attached to it as a challenge, and the
    #: stage's agent answers each challenge before the question that commits the records: before
    #: a reviewed action is asked, and after the review of the stage's end.
    review_records: Callable[[Workspace], Sequence[Any]] | None = None
    #: Set, says by its anchor whether a finding names a record the hand-off leaves out (a
    #: candidate the researcher did not pick): such a finding is published closed, as it no
    #: longer bears on what the next stage receives; it stays in the review for the trail.
    left_out: Callable[[Workspace], Callable[[str], bool]] | None = None
    #: Whether the agent that answers the challenges has the stage's tools that ask no researcher,
    #: to change a record before it answers; off, it can only keep a record (or restate the
    #: parts of a role).
    answer_with_tools: bool = True
    #: Read before a challenge is attached or answered: True once a pinned action has committed
    #: the records by their hash (a lock). Then nothing attaches a challenge or answers one, so
    #: what the researcher committed is what is handed off; a later finding stays in the review
    #: and its known risks.
    records_pinned: Callable[[Workspace], bool] | None = None
    #: Read each time a reviewed action is called: when it says True, the confirmed blocking
    #: findings are not sent back to the agent; they join the question and stay known risks, so a
    #: finding no tool can repair does not hold the action.
    keep_findings_as_risks: Callable[[Workspace], bool] | None = None
    #: The words the repair tasks start from, chosen from the workspace; ``system_prompt`` stands
    #: where this is not set.
    system_prompt_for: Callable[[Workspace], str] | None = None
    #: Finishes what a stop left half done inside a tool call. A tool call cut by a stop is never
    #: run again (its outcome is unknown), so work that follows a point of no return inside the
    #: call needs this. It runs at the start of every work step, on a first start and on every
    #: resume, after the prelude and before the contract is checked. It must change nothing when
    #: nothing is left to finish.
    recover: Callable[[RunContext, Workspace], None] | None = None
    #: Does the work that a tool marked ``defers`` left for later, and nothing when none is left.
    #: It runs before any other tool call, before an agent looks at an object, before the
    #: contract is checked and when the tools of an agent are released. It may return the
    #: milliseconds of each part it ran, by name; each run emits ``<engine_key>.settle`` with them.
    settle: Callable[[RunContext, Workspace], Mapping[str, int] | None] | None = None
    #: Work that needs a context and that a red item reads before its repair, whoever makes it (code
    #: or an agent): it gets the keys of the items about to be repaired, and runs off the event loop
    #: before the call by code and before the agent task opens. It must change nothing when
    #: nothing is due.
    before_item: Callable[[RunContext, Workspace, Sequence[str]], None] | None = None
    #: Work that needs a context and belongs to the hand-off, not to the repair loop: it runs at the
    #: start of the review step, off the event loop, before the reviewers and the question that
    #: closes the stage, so what they and the researcher read already holds what it wrote. It must
    #: change nothing when nothing is due.
    before_handoff: Callable[[RunContext, Workspace], None] | None = None
    #: The column names this stage holds in its workspace, for a stage that builds the data's
    #: description itself: the rewrite of a question keeps them as written.
    column_names: Callable[[Workspace], list[str]] | None = None
    #: Where the stage stands, counted by code from the workspace, as lines of text. Every task
    #: after the first opens with it and with what the earlier tasks reported, so an agent that
    #: starts cold does not read the workspace again to learn what was done. Empty or ``None``:
    #: the task carries only the notes of the earlier tasks.
    stage_digest: Callable[[Workspace], str] | None = None
    #: Why an agent task may not finish yet, from the workspace: work a tool left running beside
    #: the agent, or a result of it the agent has not read. The finish is refused with this text
    #: while it is not empty. ``None``: nothing runs beside the agent.
    unfinished: Callable[[Workspace], str] | None = None
    #: Waits for the work ``unfinished`` speaks of when an agent task ends, however it ended and
    #: before the contract is checked, so no object changes under a check; with ``cancel`` true
    #: (the task was interrupted) it stops that work instead, which a rerun continues from the
    #: stored state. ``None``: nothing runs beside the agent.
    background: Callable[[RunContext, Workspace, bool], Awaitable[None]] | None = None
    #: What the stage knows that a question put to the researcher does not hold: its plan and its
    #: hypotheses, as a JSON-able mapping. When the researcher asks about something the question
    #: does not name, the answer to them reads it.
    ask_context: Callable[[Workspace], dict[str, Any]] | None = None
    #: Whether a present researcher at ``milestones`` gets one question at the end of the stage,
    #: with the choice to send it back with a note. Set it only for a stage whose ``fix`` can act
    #: on a note; a note that can only become a gap is a question that changes nothing.
    stage_review: bool = False
    #: What that question shows besides the agent's work: the lines of what the stage's own code
    #: decided, which the researcher then answers for. An empty list shows nothing.
    stage_review_summary: Callable[[Workspace], list[str]] | None = None
    #: The topic label (at most 12 characters) of that question. The question carries the full
    #: frame: a label, a description for each option and the recommended option marked, all of
    #: which the localised catalog has words for.
    stage_review_header: str = "Stage review"
    #: When only owed gates are asked, the stage has no review question of its own: its summary
    #: lines and the lines of what the agent decided join the question of a ``reviewed_actions``
    #: action instead.
    review_in_ask: bool = False
    #: Lines that open the review question only, never the ask of a reviewed action.
    stage_review_gate_lines: Callable[[Workspace], list[str]] | None = None
    #: Called with the workspace and the gate id when the researcher accepts the stage at that
    #: question: it records what the stage handed over unapproved as the researcher's.
    on_stage_approved: Callable[[Workspace, str], None] | None = None
    #: Whether the stage still hands over a decision of the researcher that nobody approved. When
    #: only owed gates are asked and a note was revised, the review question comes again once
    #: while this holds, so the researcher approves or refuses it before the stage ends.
    stage_review_owes: Callable[[Workspace], bool] | None = None
    #: The outputs (names of ``outputs``) the researcher can open while that question is open:
    #: each is built and delivered before it is asked, so what they accept can be read first.
    review_reads: tuple[str, ...] = ()
    #: The limits that hold on the stage's table, one line each, which the agent's account of the
    #: stage is written from (with ``outcome_tasks`` on); code's own limits still follow it.
    stage_review_limits: Callable[[Workspace], list[str]] | None = None
    #: What a researcher's own words may settle at a question of this stage, from the workspace
    #: (``logos_engine.statements.Frame``); None, or a function that returns None, reads nothing.
    #: Words typed when refusing a call are read into candidate records, shown back to the
    #: researcher and recorded as theirs only on their confirmation.
    statements: Callable[[Workspace], Any] | None = None
    #: Rewrites the question about an action that has a topic label in plainer words for a
    #: beginner, given the question, its options and the label; it returns them unchanged when it
    #: cannot. The pipeline records the words of code beside the rewritten ones.
    reword_question: Callable[[RunContext, str, list[AskOption], str], Awaitable[Any]] | None = None
    #: What code records when the researcher accepts the stage at that question.
    on_stage_accepted: Callable[[Workspace], None] | None = None
    #: What code does with a researcher's note at the end of the stage, given the context, the
    #: workspace, the note and the answer that carried it, so what code writes cites that gate: it
    #: runs right after the note is stored (``RESEARCHER_NOTES``) and before the stage revises, off
    #: the event loop, so code acts on the words before the agent reads them. It must change
    #: nothing when the note says nothing it reads.
    on_note: Callable[[RunContext, Workspace, str, Answer], None] | None = None
    #: True makes each numbered part or line of a researcher's note at the stage review its own
    #: request, and a send-back with no second question replies once for each of them.
    split_note: bool = False
    #: Gaps the stage states from its workspace even when every contract item is met, such as a
    #: floor it did not apply because the researcher's words said otherwise.
    gaps: Callable[[Workspace], list[str]] | None = None
    #: The outcomes the contract items name (``ContractItem.outcome``): one repair task owns the
    #: items of one outcome.
    outcomes: Sequence[ContractOutcome] = ()
    #: The calls of the stage that are one model call, not an agent, each declared once: its name,
    #: the rules of its answer, its fallback and its time limit (see ``calls.CallSpec``).
    calls: Sequence[CallSpec] = ()
    #: The time limits of the stage (see ``calls.Budgets``); none declared leaves every wait open.
    #: They are enforced when the run's ``enforce_budgets`` setting is on.
    budgets: Budgets | None = None
    #: The objects code derives from other objects, again whenever those change (see
    #: ``derive.Derive``). A tool or a contract item names those it reads in its ``needs``.
    derives: Sequence[Derive] = ()
    #: The derived objects every look of an agent (``read_object``, ``contract_status``) waits for,
    #: because it may read what they write.
    look_needs: tuple[str, ...] = ()
    #: The questions code puts to the researcher, each checked before it is asked and asked one
    #: at a time while the work that does not read its answer goes on (see
    #: ``questions.Question``).
    questions: Sequence[Question] = ()
    #: The outputs the next stage cannot start without, each with the contract item that builds
    #: it (output file name to item key). An output whose builder made nothing ends the stage
    #: without its hand-off: the gaps open with it and the signal ledger holds a ``stage_gap``
    #: on ``next_stage_input`` that says why, which the Platform reads at the completion. A
    #: send-back of such a run (a revision) goes on from the workspace it left.
    handoff_items: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Add the agent's own question (``agent_question``) to a stage with no tool of that
        name; a run offers it only with ``outcome_tasks`` on."""
        if any(ht.tool.name == AGENT_QUESTION_TOOL for ht in self.tools):
            return
        action = ActionType(
            name=f"{self.engine_key}.{AGENT_QUESTION_TOOL}", group=ActionGroup.read_compute
        )
        found = {
            ht.tool.name: self.actions.get(ht.action) or CATALOGUE.get(ht.action)
            for ht in self.tools
        }
        committing = {n for n, a in found.items() if a is not None and a.group in COMMITMENTS}
        tool = question_tool(list(found), self.actions, action.name, self.hidden, committing)
        object.__setattr__(self, "tools", [*self.tools, tool])
        object.__setattr__(self, "actions", {**self.actions, action.name: action})


_SENTENCE_END = re.compile(r"[.!?](\s|$)")


def _reworder(h: HarnessSpec, ctx: RunContext) -> Any:
    """The stage's rewrite of a question bound to this run, or None when the stage has none."""
    if h.reword_question is None:
        return None
    reword = h.reword_question

    async def bound(question: str, options: list[AskOption], header: str) -> Any:
        return await reword(ctx, question, options, header)

    return bound


def outcome_problems(
    contract: Sequence[ContractItem], outcomes: Sequence[ContractOutcome]
) -> list[str]:
    """What is wrong with the outcomes of a contract: an outcome without a goal, a goal longer
    than one sentence, an outcome with fewer than two items or with the key of an item, and an
    item that names an outcome nobody declared."""
    keys = [o.key for o in outcomes]
    items = {item.key for item in contract}
    problems = [
        f"outcome keys must be distinct: {k}" for k in sorted(set(keys)) if keys.count(k) > 1
    ]
    for o in outcomes:
        goal = o.goal.strip()
        if not goal:
            problems.append(f"outcome {o.key!r} has no goal")
        elif _SENTENCE_END.search(goal):
            problems.append(
                f"the goal of outcome {o.key!r} is one sentence with no final full stop"
            )
        count = sum(1 for item in contract if item.outcome == o.key)
        if count < 2:
            problems.append(f"outcome {o.key!r} has {count} items; an outcome groups at least two")
        if o.key in items:
            problems.append(f"outcome {o.key!r} has the key of a contract item")
    for item in contract:
        if item.outcome and item.outcome not in keys:
            problems.append(f"item {item.key!r} names an unknown outcome {item.outcome!r}")
    return problems


def _check(h: HarnessSpec) -> None:
    keys = [item.key for item in h.contract]
    if repeated := sorted({k for k in keys if keys.count(k) > 1}):
        raise SpecError(f"contract item keys must be distinct: {', '.join(repeated)}")
    for item in h.contract:
        if unknown := sorted(set(item.requires) - set(keys)):
            raise SpecError(f"item {item.key!r} requires unknown items: {', '.join(unknown)}")
    if problems := outcome_problems(h.contract, h.outcomes):
        raise SpecError("; ".join(problems))
    tool_names = {ht.tool.name for ht in h.tools}
    for o in h.outcomes:
        if unknown := sorted(set(o.withheld) - tool_names):
            raise SpecError(f"outcome {o.key!r} withholds unknown tools: {', '.join(unknown)}")
    prefix = h.engine_key + "."
    for name, action in h.actions.items():
        if not name.startswith(prefix) or not action.name.startswith(prefix):
            raise SpecError(f"engine action {name!r} must start with {prefix!r}")
    for name in h.checkpoints:
        if name not in h.actions and name not in CATALOGUE:
            raise SpecError(f"checkpoint for unknown action {name!r}")
    for ht in h.tools:
        if ht.tool.name in BUILTIN_TOOLS:
            raise SpecError(f"tool name {ht.tool.name!r} is reserved for the harness")
        if ht.action not in h.actions and ht.action not in CATALOGUE:
            raise SpecError(
                f"tool {ht.tool.name!r} uses action {ht.action!r}, which the engine does not "
                "declare and the catalogue does not list"
            )
    names = [h.handoff[0], *(name for name, _, _ in h.outputs)]
    if repeated := sorted({n for n in names if names.count(n) > 1}):
        raise SpecError(f"output file names must be distinct: {', '.join(repeated)}")
    if h.reviewers and (not h.review_object or h.fix is None):
        raise SpecError("reviewers need review_object and fix")
    needs = {f"tool {ht.tool.name!r}": ht.needs for ht in h.tools}
    needs |= {f"item {item.key!r}": item.needs for item in h.contract}
    if problems := check_derives(h.derives, needs):
        raise SpecError("; ".join(problems))
    try:
        units = chain(h.prelude)
        known = {u.key for u in units}
        for unit in units:
            if missing := [k for k in unit.after if k not in known]:
                raise ValueError(f"prelude unit {unit.key!r} runs after unknown units: {missing}")
    except ValueError as exc:
        raise SpecError(str(exc)) from None
    asked = [q.key for q in h.questions]
    if repeated := sorted({k for k in asked if asked.count(k) > 1}):
        raise SpecError(f"question keys must be distinct: {', '.join(repeated)}")
    if h.reviewed_actions and not h.reviewers:
        raise SpecError("reviewed_actions need reviewers")
    for name in h.reviewed_actions:
        if name not in h.actions and name not in CATALOGUE:
            raise SpecError(f"reviewed action {name!r} is not declared")
    for out_name, key in h.handoff_items.items():
        if out_name not in names:
            raise SpecError(f"hand-off item for unknown output {out_name!r}")
        if key not in keys:
            raise SpecError(f"hand-off output {out_name!r} names unknown item {key!r}")


def _missing_handoff(
    h: HarnessSpec, state: HarnessState, absent: Collection[str], ws: Workspace
) -> list[tuple[str, str]]:
    """Each declared hand-off output that was not made, as (schema id, why in plain words). The
    item is checked again on the workspace the hand-off read: a state recorded earlier may be
    green although the item no longer holds, and then its own reason is the cause."""
    items = {item.key: item for item in h.contract}
    schemas = {h.handoff[0]: h.handoff[1], **{n: s for n, s, _ in h.outputs}}
    missing = []
    for out_name, key in h.handoff_items.items():
        if out_name not in absent:
            continue
        label = items[key].plain_label
        status = state.status.get(key)
        now = items[key].check(ws)
        named = f"{label[:1].upper()}{label[1:]}"
        if status is not None and status.state in (ItemState.red, ItemState.needs_you):
            why = f"{named} is not met: {status.reason or 'no reason given'}"
        elif not now.ok:
            why = f"{named} no longer holds: {now.reason or 'no reason given'}"
        else:
            why = f"code made nothing although {label} is met"
        missing.append((schemas[out_name], why))
    return missing


def _mark_handoff(ws: Workspace, stage: str, missing: Sequence[tuple[str, str]]) -> None:
    """Keep the ``next_stage_input`` signal of the ledger true: one that names each missing
    hand-off and why, or none when every hand-off was made."""
    refs = SignalRefs(object=NEXT_STAGE_INPUT)
    drop_signal(ws, SignalKind.stage_gap, stage, refs)
    if missing:
        detail = " ".join(f"{schema} was not made. {why}." for schema, why in missing)
        add_signal(
            ws,
            Signal(
                kind=SignalKind.stage_gap,
                layer="L2",
                severity=SignalSeverity.major,
                stage=stage,
                refs=refs,
                info_tier=InfoTier.i0,
                detail=detail,
            ),
        )


def _ended_without_handoff(state: HarnessState, stage: str) -> bool:
    """Whether the run whose final state this is ended without its hand-off."""
    wanted = signal_id(SignalKind.stage_gap, stage, SignalRefs(object=NEXT_STAGE_INPUT))
    ledger = (state.versions.get(SIGNALS) or [None])[-1] or []
    return any(s.get("id") == wanted and s.get("status") == "open" for s in ledger)


def resumed_state(ctx: RunContext, h: HarnessSpec) -> HarnessState | None:
    """The state a revision starts from when its prior run ended without its hand-off: that run's
    workspace, decisions and answers, as a new pass. The repairs, the time and the review start
    again, and an item the researcher had is red again, so the note of the send-back reaches a
    repair task. None in every other case: the run starts from the beginning."""
    revision = getattr(ctx, "revision", None)
    prior = revision.prior if revision is not None else None
    if prior is None or not h.handoff_items:
        return None
    step = next((s for s in (REVIEW, WORK) if prior.exists(s, SNAPSHOT)), None)
    if step is None:
        return None
    state = HarnessState.model_validate(prior.read_json(step, SNAPSHOT))
    if not _ended_without_handoff(state, h.engine_key):
        return None
    return new_pass(state)


def _refused_gaps(state: HarnessState) -> list[str]:
    """One gap for each action the researcher refused and that never ran afterwards, so a stage
    that ends without what the researcher would not approve says so."""
    last: dict[str, DecisionEntry] = {}
    for entry in state.entries:
        if entry.outcome is Outcome.done:
            last.pop(entry.action, None)
        elif entry.outcome is Outcome.refused and entry.reason.startswith(NOT_APPROVED):
            last[entry.action] = entry
    return [
        f"{name.partition('.')[2].replace('_', ' ')}: the researcher did not approve it, so it "
        "did not happen" + (f'. Their words: "{entry.typed}"' if entry.typed else "")
        for name, entry in last.items()
    ]


def _gaps(
    state: HarnessState, failed: Mapping[str, str] | None = None, name_limit: bool = True
) -> list[str]:
    """What the hand-off still lacks: open items, actions waiting for the researcher, the blocking
    review findings the bounded review left open, a review a limit cut short, and each reviewer
    that gave no answer (``failed``: name to reason). ``name_limit=False`` omits the review stop,
    which the caller states itself. A failure an open item already states, with
    its reason, is not stated twice."""
    gaps = [
        f"{s.key}: {s.reason}"
        for s in state.status.values()
        if s.state in (ItemState.red, ItemState.needs_you)
    ]
    gaps += [
        f"ready_to_{entry.action.partition('.')[2]}"
        for entry in state.entries
        if entry.outcome is Outcome.queued
    ]
    gaps += _refused_gaps(state)
    for risk in (state.review or {}).get("known_risks", []):
        asked = f" {risk['evidence']}" if risk.get("category") == REQUEST_CATEGORY else ""
        gaps.append(f"known risk at {risk['anchor']}: {risk['failure_scenario']}{asked}")
    gaps += state.stage_review.gaps if state.stage_review else []
    if name_limit and (stopped := (state.review or {}).get("stopped")):
        gaps.append(f"review not completed: {stopped}")
    for name, why in (failed or {}).items():
        if not any(why in gap for gap in gaps):
            gaps.append(f"review by {name} not done: {why}")
    return list(dict.fromkeys(gaps))


def _settings_model(h: HarnessSpec) -> type[BaseModel]:
    if h.settings_model is None:
        return HarnessSettings
    return create_model(  # type: ignore[call-overload]
        f"{h.settings_model.__name__}WithHarness", __base__=(h.settings_model, HarnessSettings)
    )


def _body(built: ContractModel | OutputValue) -> OutputValue:
    return built.model_dump(mode="json") if isinstance(built, ContractModel) else built


def _write_records(ctx: RunContext, state: HarnessState, ws: Workspace, stage: str) -> None:
    """The run's own record next to the hand-off: what was decided, asked and checked, and the
    limits the run stated, which the stage artifact publishes."""
    limits = [
        StatedLimit(stage=stage, item=r["item"], label=r["label"], reason=r["reason"])
        for r in ws.get(LIMITS) or []
    ]
    ctx.write(STATED_LIMITS_FILE, [x.model_dump(mode="json") for x in limits])
    ctx.write("decisions.json", [e.model_dump(mode="json") for e in state.entries])
    ctx.write("inbox.json", [i.model_dump(mode="json") for i in state.inbox])
    ctx.write("contract.json", [s.model_dump(mode="json") for s in state.status.values()])
    if state.stage_review is not None:
        ctx.write("stage_review.json", state.stage_review.model_dump(mode="json"))


def _changed_by_answer(h: HarnessSpec, ws: Workspace) -> Callable[[str, str], bool]:
    """Whether the stage's agent answered the challenge a review finding made by changing the
    record: the finding is then no longer open."""
    if h.review_records is None:
        return lambda anchor, evidence: False
    # the decisions module imports the harness, hence here
    from ..decisions import challenge_id, of_workspace

    done = {
        c.id
        for r in of_workspace(ws, h.review_records(ws))
        for c in r.challenges
        if c.state == "changed"
    }
    return lambda anchor, evidence: challenge_id(h.engine_key, anchor, evidence) in done


async def _publish_findings(
    ctx: RunContext, h: HarnessSpec, state: HarnessState, handoff: OutputValue, ws: Workspace
) -> None:
    """Publish the stage's review as one ``ReviewFindings``, so the Platform counts its findings,
    carries the blocking ones as obligations and tells the PI. An incomplete review with no
    findings publishes an error event. A finding whose challenge the stage's agent answered by
    changing the record is published closed."""
    review = state.review
    if review is None:
        return
    answered = _changed_by_answer(h, ws)
    left_out = h.left_out(ws) if h.left_out is not None else (lambda anchor: False)
    findings = wire_findings(
        review,
        can_fix=h.fix is not None and h.fix is not no_fix and ctx.settings.repair_enabled,
        changed=lambda anchor, evidence: answered(anchor, evidence) or left_out(anchor),
    )
    error = review.get("stopped")
    if ws.get(REVIEWERS_FAILED) and not error:
        error = "The independent review did not receive every answer."
    round_no = max(int(review.get("rounds") or 1), 1)
    # ``passed`` of the wire follows blocking findings only; a major finding nobody resolved is
    # not a pass, so the event says so in its error field and names how many stay open; a
    # blocking finding fails the review first, so it is named first
    still = [
        f"{count} {severity.value}"
        for severity in (Severity.blocking, Severity.major)
        if (count := sum(1 for f in findings if f.severity is severity and f.open))
    ]
    if still and not error:
        error = f"{' and '.join(still)} finding(s) of the review are still open at hand-off"
    # A review that did not run to its end is published too, with its reason: no artifact at all
    # reads as a stage nobody reviewed, and an empty one as a clean review.
    await ctx.publish_review(
        round_no,
        ("reviewed.json", f"{h.engine_key}.reviewed/v1", handoff),
        findings,
        not any(f.severity is Severity.blocking for f in findings),
        error=error,
        incomplete=review_not_done(ws, review),
    )


def _active(h: HarnessSpec) -> list[Reviewer]:
    """The reviewers that run: every one not switched off."""
    return [r for r in h.reviewers if r.start != "off"]


def to_engine_spec(h: HarnessSpec) -> EngineSpec:
    _check(h)

    async def close(
        ctx: RunContext, journal: Journal, ws: Workspace, *, name_limit: bool = True
    ) -> StepResult:
        """Record the review, the run's records, the hand-off and the other outputs; return the
        step's gaps and whether the review was complete. ``name_limit=False`` leaves the stage cap
        out of the gaps when the runner names it."""
        state = journal.state
        if h.derives:
            # what the review step changed is derived again before the hand-off reads it
            derivations = Derivations(
                ctx, ws, h.derives, h.version, background=False, known=state.derived
            )
            await derivations.settle_all()
            journal.save()
        if state.review is not None and ws.get(REVIEW) != state.review:
            # a contract item may judge the review itself (its rounds, its open risks); a rerun
            # after a stop between the review and this put does it here
            ws.put(REVIEW, state.review, Actor.code)
            state.status = await settled_refresh(ctx, h, ws, dict(state.status), state.limited)
            journal.save()
        if state.review is not None:
            ctx.write("review.json", state.review)
            # each confirmed finding is a challenge on the record it names, so the hand-off
            # carries it; one attached and answered already is not attached again
            _attach(ws, state.review.get("findings") or [])
        name, _ = h.handoff
        absent: set[str] = set()
        with span(ctx, "handoff", name):
            _write_records(ctx, state, ws, h.engine_key)
            handoff = _body(h.build_handoff(ws))
            ctx.write(name, handoff)
            for out_name, _, build in h.outputs:
                built = build(ws)
                if built is not None:
                    ctx.write(out_name, _body(built))
                else:
                    absent.add(out_name)
            await _publish_findings(ctx, h, state, handoff, ws)
        missing = _missing_handoff(h, state, absent, ws)
        if h.handoff_items:
            _mark_handoff(ws, h.engine_key, missing)
            journal.save()
        # the final state of the run, which a revision of it starts from
        ctx.write(SNAPSHOT, state.model_dump(mode="json"))
        failed = ws.get(REVIEWERS_FAILED)
        # a review a limit cut short, or a reviewer that gave no answer, is an incomplete review
        complete = None if state.review is None else not (state.review.get("stopped") or failed)
        gaps = [
            f"no hand-off: {schema} was not made, so the next stage cannot start from this "
            f"result. {why}"
            for schema, why in missing
        ]
        gaps += _gaps(state, failed, name_limit)
        if h.gaps is not None:
            gaps = list(dict.fromkeys([*gaps, *h.gaps(ws)]))
        return StepResult(gaps=gaps, review_complete=complete)

    async def _deliver_reads(ctx: RunContext, ws: Workspace) -> None:
        """Build and deliver the outputs the researcher reads before they accept the stage. A
        host that delivers nothing (a test, a replay) leaves them for the end of the stage."""
        for out_name, _, build in h.outputs:
            if out_name not in h.review_reads or (built := build(ws)) is None:
                continue
            ctx.write(out_name, _body(built))
            try:
                await ctx.deliver(out_name)
            except RuntimeError:
                logger.info("%s is delivered with the stage: this host delivers nothing", out_name)

    def _pinned(ws: Workspace) -> bool:
        return h.records_pinned is not None and h.records_pinned(ws)

    def _attach(ws: Workspace, findings: Sequence[Any]) -> None:
        if h.review_records is None or _pinned(ws):
            return
        # the decisions module imports the harness, hence here
        from ..decisions import attach_review

        attach_review(ws, findings, h.engine_key, h.review_records(ws))

    async def _answer(ctx: RunContext, ws: Workspace, findings: Sequence[Any]) -> bool:
        """Attach the confirmed findings to the records they name and let the stage's agent
        answer each open challenge of the stage, with its tools that ask no researcher. True when
        a record changed. Nothing is attached or answered once the records are pinned."""
        if h.review_records is None or _pinned(ws):
            return False
        from ..challenges import answer_challenges

        _attach(ws, findings)
        own = {
            ht.tool.name
            for ht in h.tools
            if h.answer_with_tools
            and action_of(h, ht.action).group is not PINNED
            and ht.tool.name != AGENT_QUESTION_TOOL
        }
        system = h.system_prompt_for(ws) if h.system_prompt_for else h.system_prompt
        try:
            return await answer_challenges(
                ctx, ws, h.engine_key, system, [t for t in current_tools() if t.name in own]
            )
        except StageCapReached:
            return False  # the challenges stay open and the question says so

    def _challenge_words(ws: Workspace, language: str) -> str:
        if h.review_records is None:
            return ""
        from ..challenges import challenge_entries

        return challenge_block(challenge_entries(h.review_records(ws), h.engine_key), language)

    async def before_ask(
        ctx: RunContext,
        ws: Workspace,
        pipeline: ActionPipeline,
        action: ActionType,
        journal: Journal,
    ) -> str:
        """The words of ``reviewed_words``; with ``review_in_ask`` and only owed gates asked, the
        summary of the stage and the lines of what the agent decided come first."""
        words = await reviewed_words(ctx, ws, pipeline, action)
        if not (h.review_in_ask and owed_request(ctx.request)) or action.name not in (
            h.reviewed_actions
        ):
            # the decided lines belong to the question that reviews them: a gate about something
            # else shows none, and they stay in the journal until a reviewed action asks
            if action.name not in h.reviewed_actions:
                return words
            fresh = _unshown_decided(ws, journal, h.engine_key)
            if not fresh:
                return words
            from .questions import DECIDED_LABEL

            lines = [f"- {x}" for x in fresh]
            shown_lines = capped_lines(lines, ASK_DECIDED_SHOWN, 0, ctx.language)
            block = "\n".join([DECIDED_LABEL, *shown_lines])
            return "\n".join(x for x in (block, words) if x)
        summary = h.stage_review_summary(ws) if h.stage_review_summary is not None else []
        from .questions import DECIDED_LABEL

        # what the agent changed from the student's note in an earlier stage comes first, once
        shown = list(ws.get(AGENT_CHANGES_SHOWN) or [])
        carried = [
            e
            for e in ws.get(RESEARCH_LEDGER) or []
            if e.get("subject") == NOTE_REPLY and e.get("id") not in shown
        ]
        if carried:
            ws.put(AGENT_CHANGES_SHOWN, [*shown, *(e["id"] for e in carried)], Actor.code)
        seen = set(ws.get(DECIDED_SHOWN) or [])
        kept = [
            x
            for x in journal.state.decided
            if x not in {e["value"] for e in carried} and x not in seen
        ]
        # what an earlier stage left of the requests is one line for that stage
        earlier = collapse_earlier(
            [(e["value"], str(e.get("stage") or "")) for e in carried], h.engine_key
        )
        decided_lines = [*earlier, *kept]
        ws.put(DECIDED_SHOWN, sorted({*(ws.get(DECIDED_SHOWN) or []), *kept}), Actor.code)
        decided = [
            DECIDED_LABEL,
            *capped_lines([f"- {x}" for x in decided_lines], ASK_DECIDED_SHOWN, 0, ctx.language),
        ]
        lines = [*(decided if decided_lines else []), *summary]
        return "\n".join(x for x in ("\n".join(lines), words) if x)

    async def reviewed_words(
        ctx: RunContext, ws: Workspace, pipeline: ActionPipeline, action: ActionType
    ) -> str:
        """The review of the object a pinned action commits, then the agent's answer to each
        challenge it raised, in words for its question. When an answer changed a record, the
        action goes back to the agent (``send_back``), so its guards judge the changed version."""
        obj_name = h.reviewed_actions.get(action.name)
        if obj_name is None:
            return ""
        if not ctx.settings.review_enabled:
            return "The independent review is switched off for this run: nothing here was reviewed."
        if not _active(h):
            return "Every reviewer of this stage is switched off: nothing here was reviewed."
        async with agent_tools(h, pipeline, ctx, ws):
            words = await review_before(
                ctx, obj_name, ws, _active(h), ctx.settings.review_max_rounds
            )
            found = (reviewed_record(ws, obj_name) or {}).get("found") or []
            if await _answer(ctx, ws, found):
                ws.put(CHANGED_BY_ANSWER, action.name, Actor.code)
        challenged = _challenge_words(ws, ctx.language)
        if challenged and h.review_records is not None:
            # a finding attached to a record shows once: in the challenge line with its answer
            issues = {c.issue for r in h.review_records(ws) for c in r.challenges}
            rest = [f for f in found if f.get("failure_scenario") not in issues]
            record = reviewed_record(ws, obj_name) or {}
            words = (
                review_words({**record, "found": rest}, dict(ws.get(REVIEWERS_FAILED) or {}))
                if rest or not found or ws.get(REVIEWERS_FAILED)
                else ""
            )
        return "\n".join(w for w in (words, challenged) if w)

    async def run_work(ctx: RunContext) -> StepResult:
        # a step that saved its own state continues from it; the seed is only for its first start
        seed = resumed_state(ctx, h)
        journal = Journal.open(ctx, seed)
        revision = getattr(ctx, "revision", None)
        if seed is not None and revision is not None and not revision.reused:
            # the revision goes on from the prior workspace: say so once, as copied steps do
            ctx.note_revision_reused(
                revision.prior.engine_run_id if revision.prior is not None else "",
                len(seed.versions),
            )
        ctx.bind_answer_log(
            answer_logger(
                ctx,
                journal,
                policy_for(ctx.request),
                ctx.step_key,
            )
        )
        ws = Workspace(ctx, journal)
        if h.column_names is not None:
            ctx.bind_own_columns(lambda: h.column_names(ws))
        if h.ask_context is not None:
            ctx.bind_ask_context(lambda: h.ask_context(ws))

        def send_back(action: ActionType) -> str:
            obj_name = h.reviewed_actions.get(action.name)
            if obj_name is None or not ctx.settings.review_enabled:
                return ""
            if ws.get(CHANGED_BY_ANSWER) == action.name:
                ws.put(CHANGED_BY_ANSWER, None, Actor.code)
                return ANSWERED_CHANGE
            if not h.repair_before_ask:
                return ""
            if h.keep_findings_as_risks is not None and h.keep_findings_as_risks(ws):
                return ""
            return return_blocking(ws, obj_name, ctx.settings.review_max_rounds)

        # work() re-checks the contract after every repair, so the pipeline needs no callback.
        pipeline = ActionPipeline(
            ctx,
            ws,
            policy_for(ctx.request),
            h.engine_key,
            h.guards,
            lambda: None,
            journal,
            h.checkpoints,
            lambda action: before_ask(ctx, ws, pipeline, action, journal),
            send_back if h.repair_before_ask or h.review_records is not None else None,
            note_limit=ctx.settings.note_limit,
            content_limit=ctx.settings.content_limit,
            policy_chosen=ctx.request.permission_policy is not None,
            reword=_reworder(h, ctx),
            internal_names=[
                *(t.tool.name for t in h.tools),
                *(item.key for item in h.contract),
                *h.actions,
            ],
        )
        result = StepResult()
        try:
            journal.state.status = await work(ctx, h, ws, pipeline, journal)
            if ctx.budget.exhausted and ctx.budget.binding == "stage":
                ctx.budget.ensure_open()  # work ended on the cap without an error: say so
        except StageCapReached as exc:
            # The stage cap is spent, so the runner starts no further step and no reviewer has a
            # model call left: this step records an empty review and writes the hand-off on the
            # best output. The runner names the cap in the gaps.
            journal.state.review = {
                "rounds": 0,
                "findings": [],
                "known_risks": [],
                "stopped": str(exc),
            }
            journal.save()
            result = await close(ctx, journal, ws, name_limit=False)
        journal.save()
        ctx.write(SNAPSHOT, journal.state.model_dump(mode="json"))
        return result

    async def _recheck(ctx: RunContext, journal: Journal, ws: Workspace) -> None:
        """Check the contract again after the researcher's note changed the objects."""
        journal.state.status = await settled_refresh(
            ctx, h, ws, dict(journal.state.status), journal.state.limited
        )
        journal.save()

    async def run_review(ctx: RunContext) -> StepResult:
        # The work step's final state seeds this step; this step's own saved state wins on a rerun.
        seed = HarnessState.model_validate(ctx.read_json(WORK, SNAPSHOT))
        journal = Journal.open(ctx, seed)
        ctx.bind_answer_log(
            answer_logger(
                ctx,
                journal,
                policy_for(ctx.request),
                ctx.step_key,
            )
        )
        state = journal.state
        ws = Workspace(ctx, journal)
        if h.column_names is not None:
            ctx.bind_own_columns(lambda: h.column_names(ws))
        if h.ask_context is not None:
            ctx.bind_ask_context(lambda: h.ask_context(ws))
        if h.before_handoff is not None:
            await asyncio.to_thread(h.before_handoff, ctx, ws)
        if h.reviewers and state.review is None and not ctx.settings.review_enabled:
            # an empty review that says why, so no reader takes it for a clean one
            state.review = {"rounds": 0, "findings": [], "known_risks": [], "stopped": REVIEW_OFF}
            journal.save()
        if h.reviewers and state.review is None and not _active(h):
            state.review = {
                "rounds": 0,
                "findings": [],
                "known_risks": [],
                "stopped": REVIEWERS_OFF,
            }
            journal.save()
        if h.reviewers and state.review is None and h.review_object:
            if done := reviewed_record(ws, h.review_object):
                # this version was reviewed before a pinned action: it is not reviewed twice
                state.review = outcome_of(done)
                journal.save()
        policy = policy_for(ctx.request)
        pipeline = ActionPipeline(
            ctx,
            ws,
            policy,
            h.engine_key,
            h.guards,
            lambda: None,
            journal,
            h.checkpoints,
            note_limit=ctx.settings.note_limit,
            content_limit=ctx.settings.content_limit,
            policy_chosen=ctx.request.permission_policy is not None,
        )
        # with repair off a blocking finding is not repaired: it stays a known risk
        fix = h.fix if ctx.settings.repair_enabled else no_fix

        async def repair(findings: list[HarnessFinding]) -> Revision:
            assert fix is not None  # only called when a fix exists
            return await fix(ctx, ws, findings)

        if h.reviewers and state.review is None:
            # reviewers and the fix reach the workspace and the tools as the work step's do,
            # every tool call under the run's permission policy
            active = _active(h)
            stable = {r.name for r in active if r.start == "stable"}
            # a stable reviewer that judged this very version during the work is not called again
            seeded = {
                name: found
                for name, found in stable_findings(ws, h.review_object).items()
                if name in stable
            }
            async with agent_tools(h, pipeline, ctx, ws):
                outcome = await review_loop(
                    ctx,
                    h.review_object,
                    ws,
                    active,
                    repair,
                    ctx.settings.review_max_rounds,
                    together=ctx.settings.concurrency > 1,
                    seeded=seeded,
                )
            state.review = {
                "rounds": outcome.rounds,
                "findings": [f.model_dump(mode="json") for f in outcome.findings],
                "known_risks": [f.model_dump(mode="json") for f in outcome.known_risks],
                **({"stopped": outcome.stopped} if outcome.stopped else {}),
            }
            journal.save()
        if state.review is not None and h.review_records is not None:
            # the agent answers each challenge of the review before the stage is handed off
            # and before the question at its end; a version reviewed before a pinned action
            # was answered there already
            async with agent_tools(h, pipeline, ctx, ws):
                await _answer(ctx, ws, state.review.get("findings") or [])
            journal.save()
        # the gate that carries the review is the ask of a reviewed action; an item the agent
        # handed to the researcher, or a request still open, means that ask never came, so the
        # review question is the researcher's only gate for it
        owes_researcher = bool(requests.open_of(ws)) or any(
            s.state is ItemState.needs_you for s in state.status.values()
        )
        in_ask = h.review_in_ask and owed_request(ctx.request) and not owes_researcher
        if h.stage_review and not in_ask and asks_at_the_end(policy, h.engine_key):

            def summary(ws: Workspace) -> list[str]:
                own = h.stage_review_gate_lines(ws) if h.stage_review_gate_lines else []
                lines = h.stage_review_summary(ws) if h.stage_review_summary else []
                return [*own, *lines]

            def with_challenges(ws: Workspace) -> list[str]:
                return [*summary(ws), *filter(None, _challenge_words(ws, ctx.language).split("\n"))]

            await _deliver_reads(ctx, ws)
            async with agent_tools(h, pipeline, ctx, ws):
                await ask_stage_review(
                    ctx,
                    journal,
                    ws,
                    h.checkpoints,
                    review_object=h.review_object,
                    revise=repair if fix not in (None, no_fix) else None,
                    after_revise=lambda: _recheck(ctx, journal, ws),
                    max_rounds=ctx.settings.stage_review_max_rounds,
                    policy_chosen=ctx.request.permission_policy is not None,
                    summary=with_challenges if h.review_records is not None else summary,
                    header=h.stage_review_header,
                    on_accepted=h.on_stage_accepted,
                    on_note=(lambda w, n, a: h.on_note(ctx, w, n, a)) if h.on_note else None,
                    reads=h.review_reads,
                    once=owed_request(ctx.request),
                    split_note=h.split_note,
                    on_approved=h.on_stage_approved,
                    owes=h.stage_review_owes,
                    limits=h.stage_review_limits,
                    account=(
                        account_writer(
                            ctx,
                            ws,
                            h.system_prompt_for(ws) if h.system_prompt_for else h.system_prompt,
                            h.engine_key,
                        )
                        if getattr(ctx.settings, "outcome_tasks", False)
                        else None
                    ),
                )
            if h.on_stage_approved is not None:
                # a set the researcher approved now holds: the items it met are met
                await _recheck(ctx, journal, ws)
        return await close(ctx, journal, ws)

    key = h.engine_key
    return EngineSpec(
        engine_key=key,
        version=h.version,
        steps=[
            Step(WORK, "Repair the contract items", Phase.drafting, run_work),
            Step(REVIEW, "Review and hand off", Phase.reviewing, run_review),
        ],
        primary_artifact=h.handoff[0],
        output_schemas={h.handoff[0]: h.handoff[1], **{n: schema for n, schema, _ in h.outputs}},
        input_schemas=h.input_schemas,
        required_input_schemas=h.required_input_schemas,
        # a stage that names its hand-off can be revised: the work step goes on from the
        # workspace of the run that ended without it (``resumed_state``)
        revise_entry=WORK if h.handoff_items else None,
        recover_checkpoint=recover_checkpoint,
        reads_from_previous=h.reads_from_previous,
        activity_types=[
            f"{key}.item",
            f"{key}.action",
            f"{key}.inbox_item",
            f"{key}.review",
            f"{key}.span",
            *h.activity_types,
        ],
        settings_model=_settings_model(h),
        researcher_decisions=h.researcher_decisions,
    )
