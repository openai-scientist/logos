"""The action pipeline: every action of a stage passes guards and a permission level, then leaves
a decision log entry and, when the researcher should look at it, an inbox item."""

import hashlib
import json
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from logos_contract.actions import ActionType, Level, PermissionPolicy, Presence
from pydantic import BaseModel, Field

from ..answering import current_answer_ref
from ..ask_text import split_background
from ..context import OTHER_OPTION, Answer, AnswerLog, AskOption, RunInterrupted
from ..narrate import narrate
from ..quotes import QUOTED_ABOVE, quoted_once
from .checkpoint import (
    CONTENT_LIMIT,
    NOTE_LIMIT,
    Checkpoint,
    in_language,
    plain_note,
    render,
    words,
)
from .contract import Actor, Workspace
from .host import HarnessHost
from .permissions import effective_level, floor_note, owed_request

if TYPE_CHECKING:
    from .journal import Journal

Guard = Callable[[ActionType, dict[str, Any]], str | None]  # a refusal reason, or None

APPROVE = "approve"
REJECT = "reject"
#: The option that leaves an unmet contract item as a gap of the stage.
LEAVE = "leave"
#: How many times the researcher may refuse the same action before it is not asked again: the
#: first call and this many revised ones.
MAX_REFUSALS = 2
#: The start of the reason of an action the researcher did not approve.
NOT_APPROVED = "the researcher did not approve"


_answered_by: ContextVar[str] = ContextVar("answered_by", default="agent")
_answer_text: ContextVar[str] = ContextVar("answer_text", default="")


# True while the pipeline asks about an action: its own entry records that question.
_pipeline_asking: ContextVar[bool] = ContextVar("pipeline_asking", default=False)

#: The caller whose calls the pipeline records now. Code that runs beside other calls of the same
#: action reads back only the entries its own calls made (``ActionPipeline.entries_of``).
entry_owner: ContextVar[object | None] = ContextVar("entry_owner", default=None)


def answered_by() -> str:
    """Who gave the answer that let the running action go on: ``researcher`` when the researcher
    approved it after seeing it (or does it themselves), ``agent`` when no researcher answered, as
    when a default stands in. A tool that records a statement as the researcher's reads this."""
    return _answered_by.get()


def answer_ref() -> str:
    """The id of the researcher answer that lets the running action go on; empty when no
    researcher answered (a default stands in, or the agent acts alone). A tool that records a
    decision as the researcher's cites it."""
    return current_answer_ref.get()


def answer_text() -> str:
    """The words the researcher typed with the answer that let the running action go on; empty
    when they typed none or no researcher answered. A tool that stores the researcher's own
    sentence (a teach-back) reads this, never the agent's text."""
    return _answer_text.get()


class Outcome(StrEnum):
    done = "done"
    queued = "queued"
    refused = "refused"


class ToolRefused(Exception):
    """A tool ran and changed nothing: the decision log records a refusal, not a done action."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class DecisionEntry(BaseModel):
    action: str
    level: Level
    policy_version: str
    actor: Actor
    presence: Presence
    args_digest: str
    outcome: Outcome
    reason: str = ""
    #: What the researcher typed when they did not approve.
    typed: str = ""
    #: The call as the researcher or the agent proposed it, in the words of the question.
    proposal: str = ""
    #: The question in the words code wrote, when a stage rewrote it for the researcher; empty
    #: when the researcher saw the words of code.
    question_original: str = ""
    #: The labels of the options the researcher saw; empty when no question was put.
    options: list[str] = Field(default_factory=list)
    #: The id of the option the researcher chose; empty when no question was answered.
    chosen: str = ""
    #: The workspace objects the action wrote, by name; empty when it wrote none.
    affected: list[str] = Field(default_factory=list)
    #: Who answered the question put for this action: ``researcher`` or ``agent`` (an auto-mode
    #: default); empty when no question was answered.
    answered_by: str = ""
    #: The id of the gate the answer was given at; empty when no gate carried it.
    gate_id: str = ""
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))


ASK_SUFFIX = "ask"


def answer_logger(
    ctx: HarnessHost,
    journal: "Journal",
    policy: PermissionPolicy,
    step_key: str,
) -> AnswerLog:
    """A call for ``RunContext.bind_answer_log``: each question a step puts through ``ctx.ask``
    leaves one line in the journal, ``<step>.ask``. A researcher's answer is a ``must_ask`` line
    by the user; an answer the agent gave itself (auto mode) is an ``auto`` line by the agent.
    Both end ``done``; the actor tells them apart. The objects the step wrote after the question
    are not known when it is answered, so ``affected`` stays empty. A question the pipeline puts
    for an action is recorded by the pipeline's own line, not here."""

    def log(
        question: str, options: list[AskOption], recommended: str, why: str, answer: Answer
    ) -> None:
        if _pipeline_asking.get():
            return
        by_researcher = answer.by == "researcher"
        labels = {o.id: o.label for o in options}
        entry = DecisionEntry(
            action=f"{step_key}.{ASK_SUFFIX}",
            level=Level.must_ask if by_researcher else Level.auto,
            policy_version=policy.version(),
            actor=Actor.user if by_researcher else Actor.agent,
            presence=policy.presence,
            args_digest=_digest({"question": question}),
            outcome=Outcome.done,
            reason=why,
            typed=answer.text.strip(),
            proposal=f"{question}\nRecommended: {labels.get(recommended, recommended)}",
            options=[*(o.label for o in options), OTHER_OPTION.label],
            chosen=answer.option_id,
            answered_by=answer.by,
            gate_id=answer.gate_id,
        )
        journal.state.entries.append(entry)
        journal.save()
        ctx.emit(
            f"{ctx.engine_key}.action",
            entry.model_dump(mode="json"),
            summary=_said(ctx, entry),
        )

    return log


class InboxKind(StrEnum):
    question = "question"
    review_batch = "review_batch"
    tentative = "tentative"
    deviation = "deviation"
    candidate = "candidate"
    needs_you = "needs_you"
    release_review = "release_review"


class InboxItem(BaseModel):
    id: str
    kind: InboxKind
    action: str
    object_ref: str
    question: str
    options: list[AskOption]
    recommended: str
    why: str
    blocks: list[str] = Field(default_factory=list)


#: Rewrites a question and its options in plainer words, or returns them as they are: (question,
#: options, header) -> (question, options).
Reword = Callable[[str, list[AskOption], str], Awaitable[tuple[str, list[AskOption]]]]
_OPTIONS = [AskOption(id=APPROVE, label="Approve"), AskOption(id=REJECT, label="Reject")]
#: The options of a question whose checkpoint has a header: each says what picking it does, and the
#: approval, which the agent proposes, comes first and marked.
FRAMED_OPTIONS = [
    AskOption(
        id=APPROVE,
        label="Approve (recommended)",
        description="The agent goes ahead with what is described above.",
    ),
    AskOption(
        id=REJECT,
        label="Reject",
        description="Nothing is run; type what you want changed and the agent tries again.",
    ),
]


#: The question about an action with no checkpoint: asking, and showing what already ran.
_ASK_FORMS = {"en": ("Allow {}?", "Review {}"), "vi": ("Cho phép {}?", "Xem lại {}")}


def describe(action: ActionType, args: dict[str, Any], limit: int = 300) -> str:
    """The action and its arguments in one line, so the researcher sees what they approve."""
    shown = {k: v for k, v in args.items() if k != "object_ref"}
    if not shown:
        return action.name
    text = json.dumps(shown, ensure_ascii=False, default=str, separators=(", ", ": "))
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return f"{action.name} {text}"


def _said(ctx: Any, entry: DecisionEntry) -> str:
    """The sentence of a decision's activity event: whose it was, or that it waits or is refused."""
    kind = (
        f"action.{entry.outcome.value}"
        if entry.outcome is not Outcome.done
        else f"action.{'user' if entry.actor is Actor.user else 'agent'}"
    )
    return narrate(ctx, kind, f"{entry.action}: {entry.outcome.value}")


def _digest(args: dict[str, Any]) -> str:
    text = json.dumps(args, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class ActionPipeline:
    def __init__(
        self,
        ctx: HarnessHost,
        ws: Workspace,
        policy: PermissionPolicy,
        stage_key: str,
        guards: Sequence[Guard],
        recheck: Callable[[], None],
        journal: "Journal | None" = None,
        checkpoints: Mapping[str, Checkpoint] | None = None,
        before_ask: Callable[[ActionType], Awaitable[str]] | None = None,
        send_back: Callable[[ActionType], str] | None = None,
        note_limit: int = NOTE_LIMIT,
        content_limit: int = CONTENT_LIMIT,
        policy_chosen: bool = False,
        reword: Reword | None = None,
        internal_names: Collection[str] = (),
    ):
        """With a journal, the decision log and the inbox live in it and survive a rerun.
        ``policy_chosen`` says the researcher set the permissions of this run: only then does a
        question give them as its reason.
        ``checkpoints`` (action name to words) turns a question about that action into plain
        sentences; an action without one is shown as its name and arguments. ``before_ask`` runs
        before a question about an action is put or queued and returns words (the findings of a
        review) that join the question. It reports its own failures in its words. ``send_back``
        runs after it: words it returns refuse the action without asking, and this refusal does
        not count as the researcher's. ``note_limit``
        cuts the notes of the agent and ``content_limit`` the call in words that a question
        shows. ``internal_names`` are the names of the code (tools, items, actions): a note that
        names one with an underscore stays in the log only."""
        self._ctx = ctx
        self._ws = ws
        self._policy = policy
        self._stage_key = stage_key
        self._guards = list(guards)
        self._recheck = recheck
        self._journal = journal
        self._language = getattr(ctx, "language", "en")
        self._checkpoints = in_language(checkpoints or {}, self._language)
        self._policy_chosen = policy_chosen
        self._reword = reword
        self._reworded: dict[str, str] = {}
        self._before_ask = before_ask
        self._send_back = send_back
        self._note_limit = note_limit
        self._content_limit = content_limit
        self._internal = frozenset(name for name in internal_names if "_" in name)
        self._entries: list[DecisionEntry] = journal.state.entries if journal else []
        self._inbox: list[InboxItem] = journal.state.inbox if journal else []
        self._issued = journal.state.inbox_issued if journal else 0
        self._owners: dict[int, object] = {}  # entry index to the ``entry_owner`` that made it

    @property
    def policy(self) -> PermissionPolicy:
        return self._policy

    def entries(self) -> list[DecisionEntry]:
        return list(self._entries)

    def checkpoint(self, action: str) -> Checkpoint | None:
        """The words of the questions about ``action``, or ``None`` when it has none."""
        return self._checkpoints.get(action)

    def entries_of(self, owner: object, since: int = 0) -> list[DecisionEntry]:
        """The entries from index ``since`` on that were recorded while ``entry_owner`` was
        ``owner``."""
        return [
            e for i, e in enumerate(self._entries[since:], since) if self._owners.get(i) is owner
        ]

    def inbox(self) -> list[InboxItem]:
        return list(self._inbox)

    async def submit(
        self,
        action: ActionType,
        args: dict[str, Any],
        actor: Actor,
        run: Callable[[], Awaitable[Any]],
        hint: Level | None = None,
        blocks: Sequence[str] = (),
        text: str | None = None,
        *,
        later: bool = False,
        on_queued: Callable[[InboxItem], None] | None = None,
        answer: Answer | None = None,
        options: Sequence[AskOption] | None = None,
        data: dict[str, Any] | None = None,
        preserve_prompt: bool = False,
    ) -> Outcome:
        """Guards first: a refusal is logged and ``run`` is not called. Then by level: ``auto``
        runs; ``do_then_review`` runs and adds a review item; ``must_ask`` asks the present
        researcher (only ``approve`` runs it) or queues a question while the researcher is away.
        A user actor is the one asking, so ``must_ask`` does not stop it. ``text`` is the call in
        plain words for the researcher; without it they see the action and its arguments.

        ``later`` queues the question of a ``must_ask`` call as if the researcher were away, so
        the agent goes on; ``on_queued`` gets the inbox item of a queued question. ``answer`` is
        the researcher's answer to such a question, given later: the call is not asked again and
        runs only when the answer approves it. ``options`` replace approve and reject in the
        question put now; they hold ``approve``, and another pick refuses the call with its label
        as the researcher's words when they typed none. ``data`` is what that question carries
        as data beside its words: the gate holds it as ``Gate.data``, and an event
        ``<engine>.question_data`` sends it just before the question."""
        request = getattr(self._ctx, "request", None)
        owed = request is not None and owed_request(request)
        level = effective_level(action, self._policy, self._stage_key, hint, owed)
        required = action.name in getattr(self._ctx, "researcher_decisions", ())
        if required:
            level = Level.must_ask
        note = floor_note(action, self._policy, owed)
        proposal = text or describe(action, args)
        for guard in self._guards:
            reason = guard(action, args)
            if reason:
                return self._finish(
                    action, level, args, actor, Outcome.refused, reason, proposal=proposal
                )
        if level is Level.must_ask and actor is not Actor.user:
            if self._refusals(action, args) > MAX_REFUSALS:
                return self._finish(
                    action,
                    level,
                    args,
                    actor,
                    Outcome.refused,
                    f"the researcher refused this same proposal {MAX_REFUSALS + 1} times, so it "
                    "is not asked again; propose something else or call finish",
                    proposal=proposal,
                )
            if answer is not None:  # answered later: not asked again
                if answer.option_id != APPROVE or answer.by != "researcher":
                    return self._not_approved(action, level, args, actor, proposal, answer)
                return await self._run(
                    action, level, args, actor, run, blocks, text, proposal, note, answer
                )
            notes = await self._before_ask(action) if self._before_ask is not None else ""
            if self._send_back is not None and (returned := self._send_back(action)):
                return self._finish(
                    action, level, args, actor, Outcome.refused, returned, proposal=proposal
                )
            if not required and (self._policy.presence is Presence.away or later):
                item = self._add_item(InboxKind.question, action, args, blocks, text, notes)
                if on_queued is not None:
                    on_queued(item)
                return self._finish(
                    action,
                    level,
                    args,
                    actor,
                    Outcome.queued,
                    note,
                    proposal=proposal,
                    options=_OPTIONS,
                )
            asking = _pipeline_asking.set(True)
            try:
                header = self._header(action)
                shown = list(options or (self._framed_options(action) if header else _OPTIONS))
                question = self._question(
                    action, args, text, asking=True, notes=notes, options=shown
                )
                if header and self._reword is not None and not preserve_prompt:
                    worded, shown = await self._reword(question, shown, header)
                    if worded != question:
                        self._reworded[action.name] = question
                    question = worded
                if data:
                    self._ctx.emit(
                        f"{self._ctx.engine_key}.question_data",
                        {"action": action.name, "data": data},
                        narrate(
                            self._ctx,
                            "question_data",
                            f"Data of the question about {action.name}",
                        ),
                        check=False,
                    )
                answer = await self._ctx.ask_async(
                    question,
                    shown,
                    # a call that brings its own options puts first the one it stands on
                    shown[0].id if options else APPROVE,
                    self._why_asked(action),
                    counted=False,
                    **({"header": header} if header else {}),
                    **({"data": data} if data else {}),
                    **({"yours": True} if self._yours(action) else {}),
                    **({"preserve_prompt": True} if preserve_prompt else {}),
                    action=action.name,
                )
            except RunInterrupted as exc:
                # stopped while waiting for the answer: the action has not run (only an approval
                # runs it), so the call that asked may run again on resume
                exc.before_effect = True  # type: ignore[attr-defined]
                raise
            finally:
                _pipeline_asking.reset(asking)
            if answer.option_id != APPROVE or answer.by != "researcher":
                if options and not answer.text.strip():
                    # a pick of the call's own options speaks in its label
                    label = next((o.label for o in shown if o.id == answer.option_id), "")
                    answer = answer.model_copy(update={"text": label})
                return self._not_approved(action, level, args, actor, proposal, answer, shown)
            return await self._run(
                action, level, args, actor, run, blocks, text, proposal, note, answer
            )
        return await self._run(action, level, args, actor, run, blocks, text, proposal, note, None)

    def _not_approved(
        self,
        action: ActionType,
        level: Level,
        args: dict[str, Any],
        actor: Actor,
        proposal: str,
        answer: Answer,
        shown: Sequence[AskOption] = _OPTIONS,
    ) -> Outcome:
        typed = answer.text.strip()
        reason = (
            f'{NOT_APPROVED} this and wrote: "{typed}". Change your call to follow '
            "these words and call again"
            if typed
            else f"{NOT_APPROVED} this"
        )
        return self._finish(
            action,
            level,
            args,
            actor,
            Outcome.refused,
            reason,
            typed,
            proposal=proposal,
            options=shown,
            chosen=answer.option_id,
            answered_by=answer.by,
            gate_id=answer.gate_id,
        )

    def resolve(self, item_id: str) -> None:
        """Take the question ``item_id`` out of the inbox: the researcher has answered it."""
        self._inbox[:] = [item for item in self._inbox if item.id != item_id]
        self._save()

    async def _run(
        self,
        action: ActionType,
        level: Level,
        args: dict[str, Any],
        actor: Actor,
        run: Callable[[], Awaitable[Any]],
        blocks: Sequence[str],
        text: str | None,
        proposal: str,
        note: str,
        answer: Answer | None,
    ) -> Outcome:
        """Run an action that may run: approved by ``answer``, or needing no answer (``None``)."""
        chosen = answer.option_id if answer is not None else ""
        by = answer.by if answer is not None else ("researcher" if actor is Actor.user else "agent")
        mark = self._ws.put_mark()
        token = _answered_by.set(by)
        typed = answer.text.strip() if answer is not None and by == "researcher" else ""
        said = _answer_text.set(typed)
        # only an answer of the researcher stands behind a record in their name; a call made as the
        # user with no answer cites nothing
        ref = (
            answer.ref(f"{action.name}:{_digest(args)}")
            if by == "researcher" and answer is not None
            else ""
        )
        ref_token = current_answer_ref.set(ref)
        try:
            await run()
        except ToolRefused as refused:
            return self._finish(
                action,
                level,
                args,
                actor,
                Outcome.refused,
                refused.reason,
                proposal=proposal,
                options=_OPTIONS if chosen else (),
                chosen=chosen,
                answered_by=by if chosen else "",
                gate_id=answer.gate_id if answer is not None else "",
            )
        finally:
            _answered_by.reset(token)
            _answer_text.reset(said)
            current_answer_ref.reset(ref_token)
        if level is Level.do_then_review:
            self._add_item(InboxKind.review_batch, action, args, blocks, text)
        return self._finish(
            action,
            level,
            args,
            actor,
            Outcome.done,
            note,
            typed,
            proposal=proposal,
            options=_OPTIONS if chosen else (),
            chosen=chosen,
            affected=self._ws.written_since(mark),
            answered_by=by if chosen else "",
            gate_id=answer.gate_id if answer is not None else "",
        )

    def _header(self, action: ActionType) -> str:
        """The topic label of the question about ``action``: its checkpoint's; empty when the
        checkpoint has none, and the question then has no frame."""
        found = self._checkpoints.get(action.name)
        return found.header if found is not None else ""

    def _refusals(self, action: ActionType, args: Any) -> int:
        """How many times the researcher has refused this very proposal: the action with these
        arguments. A changed proposal is asked again; the agent's own limits bound how often."""
        digest = _digest(args)
        return sum(
            1
            for e in self._entries
            if e.action == action.name
            and e.args_digest == digest
            and e.outcome is Outcome.refused
            and e.reason.startswith(NOT_APPROVED)
        )

    def _finish(
        self,
        action: ActionType,
        level: Level,
        args: dict[str, Any],
        actor: Actor,
        outcome: Outcome,
        reason: str = "",
        typed: str = "",
        *,
        proposal: str = "",
        options: Sequence[AskOption] = (),
        chosen: str = "",
        affected: Sequence[str] = (),
        answered_by: str = "",
        gate_id: str = "",
    ) -> Outcome:
        entry = DecisionEntry(
            action=action.name,
            level=level,
            policy_version=self._policy.version(),
            actor=actor,
            presence=self._policy.presence,
            args_digest=_digest(args),
            outcome=outcome,
            reason=reason,
            typed=typed,
            proposal=proposal,
            options=[o.label for o in options],
            chosen=chosen,
            affected=list(affected),
            answered_by=answered_by,
            gate_id=gate_id,
            question_original=self._reworded.pop(action.name, ""),
        )
        self._record(entry)
        return outcome

    def leave_gap(self, item_key: str, limit: str) -> None:
        """Record that code left a contract item as a gap of the stage because ``limit``, a limit
        of the stage that no answer lifts, ended its repair. It is the choice the researcher's
        "Leave it as a gap" makes, taken by code with no question put."""
        self._record(
            DecisionEntry(
                action=f"{self._stage_key}.repair",
                level=Level.auto,
                policy_version=self._policy.version(),
                actor=Actor.code,
                presence=self._policy.presence,
                args_digest=_digest({"item": item_key}),
                outcome=Outcome.done,
                reason=f"{item_key} is left as a gap: {limit}",
                chosen=LEAVE,
            )
        )

    def _record(self, entry: DecisionEntry) -> None:
        self._entries.append(entry)
        if (owner := entry_owner.get()) is not None:
            self._owners[len(self._entries) - 1] = owner
        self._save()
        self._recheck()
        self._ctx.emit(
            f"{self._ctx.engine_key}.action",
            entry.model_dump(mode="json"),
            summary=_said(self._ctx, entry),
        )

    def _add_item(
        self,
        kind: InboxKind,
        action: ActionType,
        args: dict[str, Any],
        blocks: Sequence[str],
        text: str | None = None,
        notes: str = "",
    ) -> InboxItem:
        asking = kind is InboxKind.question
        item = InboxItem(
            id=self._next_id(),
            kind=kind,
            action=action.name,
            object_ref=str(args.get("object_ref", "")),
            # the inbox shows the short part only
            question=split_background(self._question(action, args, text, asking, notes))[0],
            options=list(_OPTIONS),
            recommended=APPROVE,
            why=(
                "It needs your approval and you were away."
                if asking
                else "It ran on its own; you can send the stage back when it ends."
            ),
            blocks=list(blocks),
        )
        self._publish(item)
        return item

    def _framed_options(self, action: ActionType) -> list[AskOption]:
        """Approve and reject, each saying what picking it does: approving says what the call
        does, refusing what follows when the checkpoint says more than the default."""
        checkpoint = self._checkpoints.get(action.name)
        if checkpoint is None:
            return list(FRAMED_OPTIONS)
        approve, reject = FRAMED_OPTIONS
        return [
            approve.model_copy(update={"description": checkpoint.if_approved}),
            reject.model_copy(update={"description": checkpoint.otherwise or reject.description}),
        ]

    def _yours(self, action: ActionType) -> bool:
        checkpoint = self._checkpoints.get(action.name)
        return checkpoint is not None and checkpoint.yours

    def _why_asked(self, action: ActionType) -> str:
        if not self._policy_chosen:
            return "this decision is yours, so the run does not take it for you."
        if action.name in self._checkpoints:
            return "your permission settings ask before every action of this kind."
        return (
            f"your permission settings ask before every {action.name} "
            f"({action.group.value} action)."
        )

    def _question(
        self,
        action: ActionType,
        args: dict[str, Any],
        text: str | None,
        asking: bool,
        notes: str = "",
        options: Sequence[AskOption] = _OPTIONS,
    ) -> str:
        if asking and (asked := self._requests()):
            # what the researcher asked in the words that refused it, and where each stands
            notes = f"{notes}\n{asked}" if notes else asked
        if asking and (history := self._history(action)):
            # after the requests, so a sentence they quote is not quoted a second time here
            notes = f"{notes}\n{history}" if notes else history
        # the researcher's paragraph is quoted once in a question; a line that only points to
        # words quoted above says nothing more
        notes = quoted_once(notes).removesuffix(f"\nYou wrote earlier: {QUOTED_ABOVE}")
        checkpoint = self._checkpoints.get(action.name)
        if checkpoint is not None:
            content = text or words(args, self._content_limit)
            if notes:
                content = f"{content}\n{notes}"
            approve = next((o.label for o in options if o.id == APPROVE), "Approve")
            return render(
                checkpoint, content, reviewing=not asking, approve=approve, language=self._language
            )
        # an action with no checkpoint and no words of the agent shows its name, never its arguments
        shown = text or action.name.partition(".")[2].replace("_", " ")
        allow, review = _ASK_FORMS.get(self._language, _ASK_FORMS["en"])
        question = allow.format(shown) if asking else review.format(shown)
        return f"{question}\n{notes}" if notes else question

    def _requests(self) -> str:
        """The researcher's requests with their state, or nothing when they made none."""
        from . import requests  # noqa: PLC0415 - requests imports this module

        found = requests.lines(self._ws, words=requests.checkpoint_words(self._checkpoints))
        return "\n".join([requests.LABEL, *found]) if found else ""

    def _history(self, action: ActionType) -> str:
        """What the researcher wrote when they refused this action before, so they see that their
        words were heard. Why the agent's repair task said it could not go on is the agent
        speaking to the harness: it stays in the journal, not on the researcher's screen."""
        same = (e.typed for e in self._entries if e.action == action.name and e.typed)
        if written := list(dict.fromkeys(same)):
            return "You wrote earlier: " + "; ".join(f'"{w}"' for w in written)
        return ""

    def add_needs_you(
        self,
        item_key: str,
        label: str,
        note: str,
        missing: str,
        cause: str,
        if_stuck: str = "",
        plain_gap: str = "",
    ) -> None:
        """Ask the researcher about a contract item the run could not repair. The question is
        written here: ``label`` names the item in plain words, ``plain_gap`` is what the stage's
        code says is missing, and ``note`` (what the agent said) and ``missing`` (what the check
        found) are shown only when they hold no word of the code, each behind a prefix that names
        the speaker. ``cause`` says why the run stopped trying, and ``if_stuck`` what that means
        for the researcher. The tools tried stay in the journal. Such an item is ``must_ask`` at
        every preset: the run never settles it alone."""
        question = f"{label[:1].upper()}{label[1:]} is not finished."
        internal = self._internal | {item_key} if "_" in item_key else self._internal
        if plain_gap:
            question += f" What is missing: {plain_gap}"
        if shown := plain_note(note, self._note_limit, internal):
            question += f" What the agent reported: {shown}"
        elif plain_gap:
            pass
        elif shown := plain_note(missing, self._note_limit, internal):
            question += f" What is missing: {shown}"
        else:
            question += (
                " The notes of the run use terms of the code, so they are not shown here; the "
                "log keeps them."
            )
        if if_stuck:
            question += f" {if_stuck}"
        self._publish(
            InboxItem(
                id=self._next_id(),
                kind=InboxKind.needs_you,
                action=f"{self._stage_key}.repair",
                object_ref=item_key,
                question=question,
                options=[
                    AskOption(id="fix", label="I will fix it"),
                    AskOption(id=LEAVE, label="Leave it as a gap"),
                ],
                recommended="fix",
                why=cause,
                blocks=[item_key],
            )
        )

    def _save(self) -> None:
        if self._journal is not None:
            self._journal.save()

    def _next_id(self) -> str:
        # an answered question leaves the inbox, so the count is kept, never read back from it;
        # the items in the inbox still count for a state saved before the count was kept
        numbers = [self._issued, len(self._inbox)]
        numbers += [int(n) for i in self._inbox if (n := i.id.rpartition("-")[2]).isdigit()]
        self._issued = max(numbers) + 1
        if self._journal is not None:
            self._journal.state.inbox_issued = self._issued
        return f"{self._stage_key}-inbox-{self._issued}"

    def _publish(self, item: InboxItem) -> None:
        self._inbox.append(item)
        self._save()
        self._ctx.emit(
            f"{self._ctx.engine_key}.inbox_item",
            item.model_dump(mode="json"),
            summary=item.question,
        )
