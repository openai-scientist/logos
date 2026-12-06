"""Questions to the researcher as scheduled work: built by code, checked before they are asked,
asked one at a time through the run's one gate, and never a reason for the rest of the stage to
stand still.

A stage declares each question once (``Question``): ``build(ws)`` writes it from the workspace
(its topic label, words, options and recommended option) or returns ``None`` while what it needs is
missing, and ``on_answer(ws, answer)`` is the code that writes the answer into the workspace. The
objects it writes are its ``feeds``: the work that reads them waits for the answer, and no other
work does.

Before a question reaches the researcher, code checks it against the rules of the frame
(``FRAME``) and the question's own ``rules``. A question that breaks one is never asked: it is
recorded as refused and built again after the next change of the workspace.

A question may have a ``reword``: a model call that writes it in plainer words for a beginner. It
starts as soon as the question is built and is never waited for: when the question's turn at the
gate comes and the call has not ended, or its words break a rule of the frame, the question goes
out in the words of code.

``Questions`` is the queue of one work step. Ready questions are asked in this order: the one that
holds back the most contract items, then a question about the science (``science``), then the
one that was ready first. With ``background`` the queue asks from its own task while the repair
loop goes on; without it the loop asks every ready question itself before its next unit of work,
which is the order of a run where questions were asked inside the work. Each answer is kept in the
journal, so a rerun after a pause neither asks again nor writes the answer twice.

Compared with open-source designs: LangGraph's ``interrupt()`` stops a graph at a node until a
person answers; Temporal's signals let a workflow take an answer while it keeps running. The queue
takes the second: a question is a unit of work like any other, and only its readers wait.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..answering import under_answer
from ..context import OTHER_OPTION, Answer, AskOption, OptionFact
from ..redact import scrub
from .contract import Workspace, current_unit
from .permissions import owed_request
from .rules import HarnessRule, violations
from .timing import emit_span

if TYPE_CHECKING:
    from .journal import Journal

logger = logging.getLogger("logos_engine.harness")

#: The most characters of a question's topic label.
HEADER_MAX = 12
#: The fewest and the most options of a question's own; the run adds the option to type an answer.
OPTIONS_MIN, OPTIONS_MAX = 2, 3
#: Why a question was put, when its ``Ask`` says nothing.
WHY = "This decision is yours, so the run does not take it for you."


@dataclass(frozen=True)
class Ask:
    """A question as the researcher sees it."""

    header: str  # a topic label of at most ``HEADER_MAX`` characters
    text: str
    options: tuple[AskOption, ...]
    recommended: str  # the id of the option code suggests; it comes first
    why: str = ""
    #: The researcher is not shown the suggestion, so the answer does not lean on it: the option
    #: that is applied when no one answers still has to be one of the options.
    sealed: bool = False
    #: An open question: it may offer one option of its own, the typed answer being the main one.
    open: bool = False
    #: The agent wrote the words in the run's language: no model rewrites them for the gate.
    as_written: bool = False
    #: A stable name for what the question decides (``Gate.action``); empty when it has none.
    action: str = ""


@dataclass(frozen=True)
class Question:
    """One question of a stage; see the module docstring."""

    key: str
    build: Callable[[Workspace], Ask | None]
    #: Writes the answer into the workspace; a coroutine function is awaited, any other function
    #: runs on a worker thread.
    on_answer: Callable[[Workspace, Answer], Any]
    #: Rules of the question beyond the frame, checked on its ``Ask``.
    rules: Sequence[HarnessRule] = ()
    #: The objects ``on_answer`` writes.
    feeds: tuple[str, ...] = ()
    #: A question about the science goes before a question about anything else.
    science: bool = False
    #: Rewrites the question in plainer words: (ctx, ask) -> ask. Optional and never waited for.
    reword: Callable[[Any, Ask], Awaitable[Ask]] | None = None
    #: The agent chose to ask it (its words, not a question code puts): it counts against the
    #: questions an agent may ask in a step (``ask_limit``). A stage checks the room left first.
    counted: bool = False
    #: Apply the text checks to agent-written questions that do not use the ask quota.
    agent_written: bool = False


def _no_words(ask: Ask) -> str | None:
    return None if ask.text.strip() else "the question has no words"


def _header(ask: Ask) -> str | None:
    label = ask.header.strip()
    if not label:
        return "the question has no topic label"
    if len(label) > HEADER_MAX:
        return f"the topic label {label!r} has {len(label)} characters, more than {HEADER_MAX}"
    return None


def _count(ask: Ask) -> str | None:
    n = len(ask.options)
    if (1 if ask.open else OPTIONS_MIN) <= n <= OPTIONS_MAX:
        return None
    return f"the question has {n} options of its own, not {OPTIONS_MIN} to {OPTIONS_MAX}"


def _ids(ask: Ask) -> str | None:
    ids = [o.id for o in ask.options]
    if len(set(ids)) != len(ids):
        return "two options share an id"
    if OTHER_OPTION.id in ids:
        return f"an option has the id {OTHER_OPTION.id!r}, which the run adds itself"
    return None


def _described(ask: Ask) -> str | None:
    bare = [o.label for o in ask.options if not o.description.strip()]
    return f"these options do not say what picking them does: {', '.join(bare)}" if bare else None


def _recommended_first(ask: Ask) -> str | None:
    if ask.sealed:  # nothing is suggested to the researcher, so no option is put first
        if ask.recommended in {o.id for o in ask.options}:
            return None
        return f"the option {ask.recommended!r} that stands when no one answers is not an option"
    if not ask.options or ask.options[0].id != ask.recommended:
        return f"the recommended option {ask.recommended!r} is not the first option"
    return None


def _sourced(ask: Ask) -> str | None:
    bare = [
        o.label
        for o in ask.options
        if o.facts and not o.source_refs and not all(f.ref for f in o.facts)
    ]
    return f"these options give facts with no source: {', '.join(bare)}" if bare else None


#: The frame every question passes before it is asked.
FRAME: tuple[HarnessRule, ...] = (
    HarnessRule("A question has words.", _no_words, "Write the question."),
    HarnessRule(
        f"A question has a topic label of at most {HEADER_MAX} characters.",
        _header,
        f"Give a topic label of 1 to {HEADER_MAX} characters.",
    ),
    HarnessRule(
        f"A question offers {OPTIONS_MIN} or {OPTIONS_MAX} options of its own; with the option to "
        f"type an answer the researcher sees at most {OPTIONS_MAX + 1}.",
        _count,
        "Offer two or three options.",
    ),
    HarnessRule(
        "The options have distinct ids.", _ids, "Give each option its own id, never 'other'."
    ),
    HarnessRule("Every option says what picking it does.", _described, "Describe every option."),
    HarnessRule(
        "The recommended option comes first.", _recommended_first, "Put the suggestion first."
    ),
    HarnessRule(
        "An option that gives facts names its sources, or a source for every fact.",
        _sourced,
        "Give the card, column or record each option's facts come from.",
    ),
)


def option(
    id: str,
    label: str,
    does: str,
    facts: Mapping[str, Any],
    refs: Sequence[str],
    *,
    strategy: str = "",
) -> AskOption:
    """An option whose trade-off is shown as code-computed facts (name to value) with the
    sources they come from; ``does`` says what picking it does."""
    return AskOption(
        id=id,
        label=label,
        description=does,
        facts=[OptionFact(name=name, value=value) for name, value in facts.items()],
        source_refs=list(refs),
        strategy=strategy,
    )


def ranked(options: Iterable[AskOption], recommended: str) -> tuple[AskOption, ...]:
    """The options with the recommended one first, at most ``OPTIONS_MAX`` of them."""
    given = list(options)
    first = [o for o in given if o.id == recommended]
    rest = [o for o in given if o.id != recommended]
    return tuple([*first, *rest][:OPTIONS_MAX])


class QuestionRefused(Exception):
    """A question a tool put broke a rule of the frame or of its own, or could not be built: it
    was not asked. ``problems`` says why, in words the tool can give back to the agent."""

    def __init__(self, key: str, problems: Sequence[str]) -> None:
        self.key = key
        self.problems = list(problems)
        super().__init__(f"the question {key!r} was not asked: {'; '.join(self.problems)}")


def problems(ask: Ask, rules: Sequence[HarnessRule] = ()) -> list[str]:
    """What is wrong with ``ask`` by the frame and by ``rules``; empty when it may be asked."""
    return [problem for _, problem in violations((*FRAME, *rules), ask)]


def _dumped(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # a key json cannot write: the text of the value still has it
        return str(value)


def asked_problems(ctx: Any, ws: Workspace, question: Question, ask: Ask) -> list[str]:
    """``problems`` of ``ask``, and for a question the agent chose to ask (``counted``: its words,
    not a question code puts) the gate of student-facing text too: every number is a value of the
    workspace or a fact of an option, the prompt fits a gate, and the words are in the run's
    language when nothing translates them (``RunContext.text_problems``)."""
    found = problems(ask, question.rules)
    check = getattr(ctx, "text_problems", None)
    if found or not (question.counted or question.agent_written) or check is None:
        return found
    held = [_dumped(ws.get(name)) for name in ws.names()]
    held += [str(f.value) for o in ask.options for f in o.facts if f.value is not None]
    return check(ask.text, ask.options, ask.why, held)


def _digest(ask: Ask) -> str:
    text = json.dumps(
        [ask.header, ask.text, [o.model_dump() for o in ask.options], ask.recommended],
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


_queue: ContextVar[Questions | None] = ContextVar("harness_questions", default=None)


def current_questions() -> Questions | None:
    """The question queue of the running work step, or ``None`` outside one."""
    return _queue.get()


@contextmanager
def bound_questions(queue: Questions) -> Iterator[None]:
    token = _queue.set(queue)
    try:
        yield
    finally:
        _queue.reset(token)


class Questions:
    """The question queue of one work step; see the module docstring."""

    def __init__(
        self,
        ctx: Any,
        ws: Workspace,
        questions: Sequence[Question],
        journal: Journal | None,
        *,
        background: bool = False,
        blocks: Callable[[Question], int] = lambda q: 0,
    ) -> None:
        self._ctx = ctx
        self._ws = ws
        self.journal = journal
        self._questions: dict[str, Question] = {}
        self.background = background
        self._blocks = blocks
        self._order: dict[str, int] = {}  # the order in which questions were first ready
        self._refused: dict[str, str] = {}  # key to the digest of the broken question refused
        self._rewording: dict[str, tuple[str, asyncio.Task[Ask]]] = {}
        self._open: str | None = None
        self._open_feeds: tuple[str, ...] = ()  # what the open question writes
        self._lock = asyncio.Lock()  # one question at the gate at a time
        self._objects: dict[str, asyncio.Lock] = {}  # one writer of an object at a time
        self._wake = asyncio.Event()
        self._serving: asyncio.Task[None] | None = None
        self._stop_watch: Callable[[], None] | None = None
        self._error: BaseException | None = None
        #: The keys of the questions asked by this process, in order.
        self.asked: list[str] = []
        for question in questions:
            self.add(question)

    def add(self, question: Question) -> None:
        """Queue ``question``; a key already queued or answered is not queued twice."""
        if question.key not in self._questions:
            self._questions[question.key] = question
            self._wake.set()

    def answered(self, key: str) -> bool:
        return self.journal is not None and key in self.journal.state.answered

    @asynccontextmanager
    async def writing(self, names: Iterable[str]) -> AsyncIterator[None]:
        """Hold the objects ``names`` while one writer writes them: an answer and a tool of the
        agent that write one object never run at once. Taken in name order, so two writers never
        wait for each other."""
        async with AsyncExitStack() as held:
            for name in sorted(set(names)):
                await held.enter_async_context(self._objects.setdefault(name, asyncio.Lock()))
            yield

    def _ready(self) -> list[tuple[Question, Ask]]:
        """The questions that can be asked now, in the order they are asked."""
        found: list[tuple[Question, Ask]] = []
        for question in self._questions.values():
            if self.answered(question.key) or question.key == self._open:
                continue
            try:
                ask = question.build(self._ws)
            except Exception as exc:  # noqa: BLE001 - a question that cannot be built waits
                logger.warning("question %s: build failed: %s", question.key, scrub(f"{exc!r}"))
                continue
            if ask is None:
                continue
            if found_problems := asked_problems(self._ctx, self._ws, question, ask):
                self._refuse(question, ask, found_problems)
                continue
            self._order.setdefault(question.key, len(self._order))
            self._start_reword(question, ask)
            found.append((question, ask))
        found.sort(key=lambda qa: (-self._blocks(qa[0]), not qa[0].science, self._order[qa[0].key]))
        return found

    def _refuse(self, question: Question, ask: Ask, found: list[str]) -> None:
        """Record once that a built question broke a rule and was not asked."""
        digest = _digest(ask)
        if self._refused.get(question.key) == digest:
            return
        self._refused[question.key] = digest
        logger.warning("question %s not asked: %s", question.key, "; ".join(found))
        emit_span(self._ctx, "question", question.key, 0, result="rejected")

    def held(self) -> set[str]:
        """The objects that a question that is open or ready will write: their readers wait."""
        names = {name for q, _ in self._ready() for name in q.feeds}
        return names | set(self._open_feeds)

    def busy(self) -> bool:
        """True while a question is open or ready to be asked."""
        return self._open is not None or bool(self._ready())

    def _start_reword(self, question: Question, ask: Ask) -> None:
        if question.reword is None:
            return
        digest = _digest(ask)
        running = self._rewording.get(question.key)
        if running is not None and running[0] == digest:
            return
        if running is not None:
            running[1].cancel()
        self._rewording[question.key] = (
            digest,
            asyncio.ensure_future(question.reword(self._ctx, ask)),
        )

    def _worded(self, question: Question, ask: Ask) -> tuple[Ask, bool]:
        """The question as it goes out: the plainer words when their call has ended with words
        that pass the frame, else the words of code. True when the plainer words are used."""
        running = self._rewording.pop(question.key, None)
        if running is None:
            return ask, False
        digest, task = running
        if digest != _digest(ask) or not task.done():
            task.cancel()  # never waited for
            return ask, False
        if task.cancelled() or task.exception() is not None:
            return ask, False
        worded = task.result()
        # the plainer words may change the words and the labels, never the choice offered
        same_choice = [o.id for o in worded.options] == [o.id for o in ask.options]
        if not same_choice or worded.recommended != ask.recommended or problems(worded):
            return ask, False
        return replace(worded, header=worded.header or ask.header, action=ask.action), True

    async def _answer(self, question: Question, shown: Ask, why: str) -> Answer:
        """Put ``shown`` at the gate and give the answer to ``question.on_answer``."""
        answer = await self._ctx.ask_async(
            shown.text,
            list(shown.options),
            shown.recommended,
            shown.why or why or WHY,
            counted=question.counted,
            header=shown.header,
            **({"action": shown.action} if shown.action else {}),
            **({"sealed": True} if shown.sealed else {}),
            **({"as_written": True} if shown.as_written else {}),
        )
        token = current_unit.set(f"question:{question.key}")
        try:
            async with self.writing(question.feeds):
                with under_answer(answer.ref(f"question:{question.key}")):
                    if inspect.iscoroutinefunction(question.on_answer):
                        await question.on_answer(self._ws, answer)
                    else:
                        await asyncio.to_thread(question.on_answer, self._ws, answer)
        finally:
            current_unit.reset(token)
        return answer

    async def ask_one(self) -> bool:
        """Ask the first ready question and write its answer; False when none is ready."""
        async with self._lock:
            ready = self._ready()
            if not ready:
                return False
            question, ask = ready[0]
            shown, reworded = self._worded(question, ask)
            self._open, self._open_feeds = question.key, question.feeds
            started = time.monotonic()
            try:
                answer = await self._answer(question, shown, ask.why)
                with self.journal.changing() as state:
                    state.answered[question.key] = {
                        "option": answer.option_id,
                        "text": answer.text,
                        "by": answer.by,
                        "question": shown.text,
                        **({"original": ask.text} if reworded else {}),
                    }
                self.asked.append(question.key)
            finally:
                self._open, self._open_feeds = None, ()
                emit_span(
                    self._ctx,
                    "question",
                    question.key,
                    round((time.monotonic() - started) * 1000),
                    result="accepted" if reworded or question.reword is None else "fallback",
                )
            return True

    async def ask_for(self, question: Question) -> Answer:
        """Ask ``question`` now, for a tool of the agent that needs the answer in its own call.

        The question is built and checked against the frame and its rules first: one that breaks
        a rule is never asked and ``QuestionRefused`` says why. It waits its turn at the gate
        behind a question already open, and while it is open the work that reads what it feeds
        waits. Its answer goes to ``on_answer`` and is returned. It is not kept in the journal:
        the run's record of asks gives a rerun of the tool the same answer in the same order, and
        ``on_answer`` runs again with it."""
        ask = question.build(self._ws)
        if ask is None:
            raise QuestionRefused(question.key, ["what the question needs is not known yet"])
        if found := asked_problems(self._ctx, self._ws, question, ask):
            self._refuse(question, ask, found)
            raise QuestionRefused(question.key, found)
        async with self._lock:
            self._open, self._open_feeds = question.key, question.feeds
            started = time.monotonic()
            result = "accepted"
            try:
                return await self._answer(question, ask, ask.why)
            except BaseException:
                result = "cancelled"
                raise
            finally:
                self._open, self._open_feeds = None, ()
                emit_span(
                    self._ctx,
                    "question",
                    question.key,
                    round((time.monotonic() - started) * 1000),
                    result=result,
                )

    async def ask_all(self) -> int:
        """Ask every ready question, one after another; return how many were asked."""
        asked = 0
        while await self.ask_one():
            asked += 1
        return asked

    def start(self) -> None:
        """With ``background``, ask from a task of the queue's own from now on; a question that
        becomes ready after a put is asked without the loop asking for it."""
        if not self.background or self._serving is not None:
            return
        loop = asyncio.get_running_loop()
        self._stop_watch = self._ws.watch(lambda _name: loop.call_soon_threadsafe(self._wake.set))
        self._serving = asyncio.ensure_future(self._serve())

    async def _serve(self) -> None:
        try:
            while True:
                self._wake.clear()
                if not await self.ask_one():
                    await self._wake.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # a pause at the gate, or an answer code could not write
            self._error = exc

    def check(self) -> None:
        """Raise what ended the background asking (a pause at the gate, a failed answer), so the
        step stops as it would had it asked itself."""
        if self._error is not None:
            raise self._error

    async def settle(self) -> int:
        """Ask every question that is ready now, the one at the gate included, and return when
        none is left open or ready."""
        self.check()
        return await self.ask_all()

    async def close(self) -> None:
        """Stop asking from the background and drop the rewrites still running. A question at the
        gate keeps the gate: a stop cancels it with the step."""
        if self._stop_watch is not None:
            self._stop_watch()
        if self._serving is not None:
            self._serving.cancel()
            try:
                await self._serving
            except asyncio.CancelledError:
                pass
            self._serving = None
        for _, task in self._rewording.values():
            task.cancel()
        self._rewording.clear()


def ask_question(ctx: Any, question: Question) -> Answer:
    """``Questions.ask_for`` for a tool run on a worker thread. Without a queue (a host that runs
    no work step) the question passes the same checks and goes straight to the run's gate."""
    queue = current_questions()
    if queue is not None:
        return ctx._blocking(queue.ask_for(question))
    from .loop import current_workspace

    ws = current_workspace()
    ask = question.build(ws)
    if ask is None:
        raise QuestionRefused(question.key, ["what the question needs is not known yet"])
    if found := asked_problems(ctx, ws, question, ask):
        raise QuestionRefused(question.key, found)
    answer = ctx.ask(
        ask.text,
        list(ask.options),
        ask.recommended,
        ask.why or WHY,
        counted=question.counted,
        header=ask.header,
        **({"action": ask.action} if ask.action else {}),
        **({"sealed": True} if ask.sealed else {}),
        **({"as_written": True} if ask.as_written else {}),
    )
    with under_answer(answer.ref(f"question:{question.key}")):
        question.on_answer(ws, answer)
    return answer


def owed(ctx: Any) -> bool:
    """True when the run is light with the ``milestones`` preset: only a gate the researcher is
    owed is asked (an S4 decision, a fact only they know, a disagreement between the agent's two
    readings); every other ask is decided by the agent and listed."""
    request = getattr(ctx, "request", None)
    return request is not None and owed_request(request)


#: The heading of the block that opens a stage review, and the words of each line in it. The
#: Vietnamese catalog translates both, so a line reads in the run's language without a model.
DECIDED_LABEL = "What the agent decided:"
DECIDED_TOPIC = 'For "'
DECIDED_TOOK = '" the agent chose "'
DECIDED_WHY = ". Why it matters for the conclusion: "
DECIDED_UNDO = " To change it, say so in your note at this review."


def decided_line(ask: Ask, why: str) -> str:
    """One plain sentence for a stage review, built from its parts: what the agent took, why it
    matters for the conclusion, and how to change it. No id or code is shown."""
    taken = next((o for o in ask.options if o.id == ask.recommended), ask.options[0])
    what = f'{DECIDED_TOPIC}{ask.header or "this step"}{DECIDED_TOOK}{taken.label}"'
    if taken.description:
        what += f" ({taken.description})"
    reason = why.strip() if why.strip().endswith((".", "!", "?")) else f"{why.strip()}."
    return f"{what}{DECIDED_WHY}{reason}{DECIDED_UNDO}"


async def ask_or_decide(
    ctx: Any, question: Question, *, why: str, fact: tuple[str, str] | None = None
) -> Answer:
    """``ask_question`` for a question that is not always owed. When the run is ``owed`` (only
    owed gates are asked), the question is not asked: the recommended option is taken with ``by``
    ``agent``, the run records it as an assumption, ``question.on_answer`` writes it, and a line
    saying what, why and how to reverse it goes to the stage review. Otherwise the question is
    asked as today. ``fact`` (a decision kind and subject) is accepted for callers but not used
    yet: a fact the ledger holds is still asked, since its value is not mapped to an option."""
    if not owed(ctx):
        if (queue := current_questions()) is not None:
            return await queue.ask_for(question)
        return await asyncio.to_thread(ask_question, ctx, question)
    from .loop import current_workspace

    ws = current_workspace()
    ask = question.build(ws)
    if ask is None:
        raise QuestionRefused(question.key, ["what the question needs is not known yet"])
    if found := asked_problems(ctx, ws, question, ask):
        raise QuestionRefused(question.key, found)
    taken = next(o for o in ask.options if o.id == ask.recommended)
    reason = ask.why or why or WHY
    ctx.assume(ask.text, [o.label for o in ask.options], taken.label, reason)
    # the recommendation is code's, taken as it stands: nobody weighed it, so it is not the agent's
    answer = Answer(option_id=taken.id, label=taken.label, text="", by="code")
    queue = current_questions()
    token = current_unit.set(f"question:{question.key}")
    try:
        async with queue.writing(question.feeds) if queue is not None else AsyncExitStack():
            if inspect.iscoroutinefunction(question.on_answer):
                await question.on_answer(ws, answer)
            else:
                await asyncio.to_thread(question.on_answer, ws, answer)
    finally:
        current_unit.reset(token)
    ws.note_decided(decided_line(ask, why))
    return answer


__all__ = [
    "DECIDED_LABEL",
    "DECIDED_TOOK",
    "DECIDED_TOPIC",
    "DECIDED_UNDO",
    "DECIDED_WHY",
    "FRAME",
    "HEADER_MAX",
    "Ask",
    "Question",
    "QuestionRefused",
    "Questions",
    "ask_or_decide",
    "ask_question",
    "bound_questions",
    "current_questions",
    "decided_line",
    "option",
    "owed",
    "problems",
    "ranked",
]
