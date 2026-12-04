"""Contract items: the checks a stage output must pass, and the versioned workspace they read."""

import json
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from logos_contract.handoff_decisions import ANY_VALUE
from pydantic import BaseModel

from ..answering import refusal as answer_refusal
from .host import HarnessHost

if TYPE_CHECKING:
    from .actions import DecisionEntry
    from .journal import Journal


#: The key of the scheduled unit whose code is running, for the record of each put.
current_unit: ContextVar[str | None] = ContextVar("harness_unit", default=None)


def _as_reloaded(value: Any) -> Any:
    """``value`` as a later step reads it back from its saved file: the keys of every mapping in
    the store's order, a tuple as a list, and no part shared with the caller's object. A plan
    hashed in the step that put an object and in the step that reloads it is then the same plan;
    without this, a list built in the order of a mapping's keys changed between the two. A value
    that is not JSON (a test's object) is kept as it is."""
    if not isinstance(value, dict | list | tuple):
        return value
    try:
        return json.loads(json.dumps(value, sort_keys=True))
    except (TypeError, ValueError):
        return value


class Actor(StrEnum):
    user = "user"
    agent = "agent"
    pi = "pi"
    code = "code"


class Workspace:
    """The objects of a stage run. Every ``put`` adds a version, saved as ``<name>.v<n>.json``;
    older versions stay. ``get`` returns the latest one. With a journal the versions live in it
    and survive a rerun of the step; values must then be JSON-able.

    Puts are taken one at a time under a lock, since units of a stage may run at once. A put made
    by a scheduled unit records the unit's key beside the version. Each function given to
    ``watch`` is told the name of every put, after the put is saved."""

    def __init__(self, ctx: HarnessHost, journal: "Journal | None" = None):
        self._ctx = ctx
        self._journal = journal
        self._versions: dict[str, list[Any]] = journal.state.versions if journal else {}
        self._user_puts: list[str] = journal.state.user_puts if journal else []
        self._units: dict[str, dict[str, str]] = journal.state.put_units if journal else {}
        self._put_log: list[str] = []  # the name of every put of this process, in order
        # one lock with the journal: a save of the state never runs in the middle of a put
        self._lock = journal.lock if journal is not None else threading.RLock()
        self._watchers: list[Callable[[str], None]] = []

    def __getstate__(self) -> dict[str, Any]:
        """A copy (``copy.deepcopy``, pickle) takes the objects, not the lock or the watchers of
        this one."""
        state = dict(self.__dict__)
        del state["_lock"], state["_watchers"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = self._journal.lock if self._journal is not None else threading.RLock()
        self._watchers = []

    def watch(self, watcher: Callable[[str], None]) -> Callable[[], None]:
        """Tell ``watcher`` the name of every later put; returns the function that stops it."""
        self._watchers.append(watcher)
        return lambda: self._watchers.remove(watcher) if watcher in self._watchers else None

    def note_decided(self, line: str) -> None:
        """Keep one line of what the agent decided in place of a question the researcher was not
        owed (what, why, how to reverse); the stage review and the next owed question list it."""
        if self._journal is None:
            return
        with self._journal.changing() as state:
            if line not in state.decided:
                state.decided.append(line)

    @property
    def ctx(self) -> Any:  # a stage's host is its RunContext; its code reads the run's files
        """The host, for code that reads the run's stored files (a guard has no other way to
        reach them)."""
        return self._ctx

    def names(self) -> list[str]:
        return sorted(self._versions)

    def get(self, name: str) -> Any | None:
        versions = self._versions.get(name)
        return versions[-1] if versions else None

    def answer_of(self, ref: str) -> Any | None:
        """The researcher's answer the run's gate ``ref`` (``gate:<id>``) was answered with; None
        when the run holds no such answer."""
        held = getattr(self._ctx, "gate_answers", None) or {}
        return held.get(ref.removeprefix("gate:")) if ref.startswith("gate:") else None

    def put(
        self,
        name: str,
        value: Any,
        actor: Actor,
        *,
        answer_ref: str = "",
        answer: Any | None = None,
        said: str = "",
        quote: str = "",
    ) -> int:
        """Add a version of ``name``. A put as ``Actor.user`` is the researcher's own act and must
        be given the answer it rests on, by the rule of ``answering.refusal`` that also decides a
        decision: ``answer`` (their answer at a gate, whose chosen option may set nothing or this
        object) or ``answer_ref`` ``gate:<id>`` of an answer this run holds, or ``quote:<what>``
        with ``said`` (their words) and ``quote`` (what of them the value holds). Without it the
        value is written as the agent's and the reason is kept as a decided line, which the stage
        review shows."""
        if actor is Actor.user:
            ref = answer_ref or (answer.ref(name) if answer is not None else "")
            if answer is None:
                answer = self.answer_of(ref)
            if why := answer_refusal(
                ref, name, ANY_VALUE, value, answer=answer, said=said, quote=quote
            ):
                self.note_decided(f"{name} is not recorded as the researcher's: {why}")
                actor = Actor.agent
        with self._lock:
            versions = self._versions.setdefault(name, [])
            value = _as_reloaded(value)
            versions.append(value)
            version = len(versions)
            if self._journal is not None:
                self._journal.record_version(name, value)
            self._put_log.append(name)
            if actor is Actor.user and name not in self._user_puts:
                self._user_puts.append(name)
            if (unit := current_unit.get()) is not None:
                self._units.setdefault(name, {})[str(version)] = unit
            self._save()
            # A number, a bool or None is saved as its JSON text; the store writes a str as is.
            saved = value if isinstance(value, dict | list) else json.dumps(value)
            self._ctx.write(f"{name}.v{version}.json", saved)
        for watcher in list(self._watchers):
            watcher(name)
        return version

    def update(
        self, name: str, change: Callable[[Any | None], Any], actor: Actor, **given: Any
    ) -> int:
        """Put ``change(current value)`` as the next version, with no other put between the read
        and the write: two writers that each change one field of an object both keep theirs.
        ``given`` is the answer of ``put``."""
        with self._lock:
            return self.put(name, change(self.get(name)), actor, **given)

    def exclusive(self) -> Any:
        """The lock every put takes, for a caller that reads an object and writes it back (or
        writes several objects that belong together): ``with ws.exclusive():``. It is re-entrant,
        so a put or an ``update`` inside it is fine."""
        return self._lock

    def put_mark(self) -> int:
        """A point in the order of puts; ``written_since`` names what was put after it."""
        return len(self._put_log)

    def written_since(self, mark: int) -> list[str]:
        """The names put after ``mark``, each once, in the order first put."""
        return list(dict.fromkeys(self._put_log[mark:]))

    def history(self, name: str) -> list[int]:
        return list(range(1, len(self._versions.get(name, [])) + 1))

    def unit_of(self, name: str, version: int) -> str | None:
        """The scheduled unit that put this version of ``name``; ``None`` when no unit did."""
        return self._units.get(name, {}).get(str(version))

    def versions(self, name: str) -> list[Any]:
        """Every version of ``name``, oldest first."""
        return list(self._versions.get(name, []))

    def researcher_words(self, action: str | None = None, with_approved: bool = False) -> list[str]:
        """What the researcher typed when they did not approve an action of this stage, oldest
        first and without repeats; only those about ``action`` when it is given. They stand as
        instructions for the rest of the stage: the decision log keeps them through a pause, a
        restart and a send-back. ``with_approved`` adds the words typed together with an approval.
        Empty without a journal."""
        if self._journal is None:
            return []
        return list(
            dict.fromkeys(
                e.typed
                for e in self._journal.state.entries
                if e.typed
                and (with_approved or e.outcome != "done")
                and (action is None or e.action == action)
            )
        )

    def decision_entries(self) -> "list[DecisionEntry]":
        """A copy of the stage's decision log, oldest first; empty without a journal."""
        return list(self._journal.state.entries) if self._journal is not None else []

    def review_stop_reason(self) -> str | None:
        """Why the stage's independent review stopped, including before hand-off."""
        review = self._journal.state.review if self._journal is not None else None
        return (review or {}).get("stopped")

    def take_user_put(self, name: str) -> bool:
        """True once after a user put on ``name``."""
        if name in self._user_puts:
            self._user_puts.remove(name)
            self._save()
            return True
        return False

    def _save(self) -> None:
        if self._journal is not None:
            self._journal.save()


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    reason: str = ""
    not_applicable: bool = False
    #: One sentence, written by code with its count (``0 records``, ``no column named``), saying
    #: that a met row (green, or not applicable over a gap) holds nothing. The row stays met;
    #: the loop shows the fact, opens one task to fill it and states it as a limit.
    empty: str = ""


class ItemState(StrEnum):
    red = "red"
    green = "green"
    not_applicable = "not_applicable"
    needs_you = "needs_you"


@dataclass(frozen=True)
class ContractItem:
    key: str
    covers: str  # the object field the item checks
    check: Callable[[Workspace], CheckResult]
    #: Items that must be met (green or not applicable) before this one gets a repair task.
    requires: tuple[str, ...] = ()
    #: The one tool call (tool name, arguments) that alone makes this red item met, when the
    #: workspace holds everything that call needs and the call takes no judgment: no choice of
    #: the model changes its result. ``None`` when there is no such call. The loop makes the call
    #: through the action pipeline before it starts an agent task, so the permission level of the
    #: action still holds. It is made at most three times per item, and not again while the
    #: item is red for the same reason.
    by_code: Callable[[Workspace], tuple[str, BaseModel] | None] | None = None
    #: The one tool call code makes for this red item when the stage ends on its time limit, so
    #: a question that only the researcher can answer is still put once, on the evidence held. It
    #: is made through the action pipeline like ``by_code``, once, before the item is left as a
    #: gap; a call that is queued for an away researcher leaves the item waiting, not a gap.
    #: ``None`` when the item asks nothing at the limit.
    at_time_limit: Callable[[Workspace], tuple[str, BaseModel] | None] | None = None
    #: The one tool call code makes for this red item when its repair has ended with the item still
    #: red (the agent gave up, or the task spent its turns or its budget), so the question that
    #: only the researcher can answer is put by code on the evidence held, and put again until the
    #: item is met. Each ask is a gate for the researcher, so there is no cap. It is made through
    #: the action pipeline like ``by_code``. The item gets no further agent task meanwhile, except
    #: one to make a change the researcher typed. ``None`` when the item asks nothing then, or
    #: when the call is not ready (the answer of the function).
    at_task_end: Callable[[Workspace], tuple[str, BaseModel] | None] | None = None
    #: What the researcher calls this item, as a noun phrase that follows "finish" ("the cleaning
    #: recipe"). Empty: the key with spaces for underscores.
    label: str = ""
    #: What it means for the researcher that this item stays unmet, in plain words. It joins the
    #: question about the item.
    if_stuck: str = ""
    #: What code does when the repair of this red item has ended, before the researcher is asked.
    #: True when it changed the workspace, so the item is checked again.
    last_resort: Callable[[Workspace], bool] | None = None
    #: Asked when the agent calls ``cannot_repair`` in a task of this item. A non-empty answer
    #: refuses the call and tells the agent what to do instead; the call is not recorded. Empty:
    #: the item may be given up.
    give_up_refusal: Callable[[Workspace], str] | None = None
    #: The stage limit (a round cap, a share of the tokens) that keeps this item unmet, in plain
    #: words; empty when no limit is reached. Asked when the repair of the red item has ended and
    #: the item would go to the researcher: with a limit, code leaves the item as a gap of the
    #: stage and puts no question, since no answer of the researcher lifts a limit.
    limit_reached: Callable[[Workspace], str] | None = None
    #: The key of the outcome this item belongs to: one repair task then owns every item of that
    #: outcome. Empty: the item is repaired alone.
    outcome: str = ""
    #: What this red item still lacks and what the researcher should answer, written by code in
    #: plain words. It joins the question about the item, whose notes may be hidden for using terms
    #: of the code. ``None`` or an empty answer: the question says only what those notes allow.
    plain_gap: Callable[[Workspace], str] | None = None
    #: A draft of the repair that code builds from the workspace, as text. It joins the task of a
    #: red item, so the agent edits what needs judgment instead of typing what the workspace
    #: already holds. Empty or ``None``: the task carries no draft.
    draft: Callable[[Workspace], str] | None = None
    #: The derived objects (``HarnessSpec.derives``) the check reads. While one of them is being
    #: computed the item gets no repair task, and a check that cannot read its new version says
    #: the item is not judged yet, never that it is met.
    needs: tuple[str, ...] = ()
    #: The opening of the agent's task for this red item, written by the stage from the workspace:
    #: what the task is and how it ends, in place of the repair words every item gets. Empty or
    #: ``None``: the task asks for a repair of the item, as for every other item.
    task: Callable[[Workspace], str] | None = None
    #: The share of the stage budget the tasks of this item may spend, in place of the setting
    #: ``item_budget_share``, for an item that is the main work of its stage. ``None``: the setting.
    budget_share: float | None = None
    #: The most turns of one task of this item. ``None``: the stage's ``repair_turns``.
    turns: int | None = None
    #: The name of the hard boundary this item protects ("S2"). Empty: the item is evidence only,
    #: so when its repair ends unmet it is left as a stated limit and the items that need it go on.
    #: An item with a boundary must be met, and goes to the researcher when it cannot be.
    boundary: str = ""
    #: Active seconds and tokens this item leaves for the work that follows, as an outcome's
    #: ``reserve`` does, so an item that runs between two outcomes cannot spend what the later one
    #: was kept.
    reserve: Callable[[Any], tuple[float, int]] | None = None

    @property
    def plain_label(self) -> str:
        return self.label or self.key.replace("_", " ")


@dataclass(frozen=True)
class ContractOutcome:
    """A group of contract items with one goal. One repair task owns the group: it may change any
    object of it, in any order, and it is done when every item of the group is met."""

    key: str
    #: The goal in plain words, one sentence with no final full stop.
    goal: str
    #: The opening of the task, written by the stage from the workspace: one goal for the agent to
    #: reach in its own order, in place of "reach this outcome". Its items are feedback rows, not
    #: separate tasks: the agent finishes when it judges the work done, and an item without a
    #: boundary that is still red then stays a stated limit, with the check's reason. An item with
    #: a boundary must still be met. ``None``: the outcome is met when every item of it is.
    task: Callable[[Workspace], str] | None = None
    #: The share of the stage budget the task of this outcome may spend, in place of the setting
    #: ``outcome_budget_share``. ``None``: the setting.
    budget_share: float | None = None
    #: The most turns of one task of this outcome. ``None``: the setting ``outcome_max_turns``.
    turns: int | None = None
    #: The share of the stage's time limit after which the tasks of this outcome end, so the
    #: outcomes that follow keep the rest of it. ``None``: only the limit of the stage and of one
    #: task apply.
    ends_at: float | None = None
    #: Active seconds and tokens this outcome leaves for the work that follows.
    reserve: Callable[[Any], tuple[float, int]] | None = None
    #: The names of the stage's tools the task of this outcome is not offered. Each tool offered
    #: costs its schema in every turn of the task, so a task leaves out the tools of work that
    #: belongs to another outcome. ``()``: it is offered them all.
    withheld: tuple[str, ...] = ()


class ItemStatus(BaseModel):
    key: str
    state: ItemState
    reason: str = ""
    spent_tokens: int = 0
    #: What ``CheckResult.empty`` said of a met row; empty when the row holds something.
    empty: str = ""


def evaluate(
    items: Sequence[ContractItem], ws: Workspace, previous: Mapping[str, ItemStatus]
) -> dict[str, ItemStatus]:
    """Run every check. An item that needs the researcher stays so until the researcher puts a new
    value in the field it covers. A check that raises turns its item red and the run goes on."""
    result: dict[str, ItemStatus] = {}
    for item in items:
        before = previous.get(item.key)
        spent = before.spent_tokens if before else 0
        if before and before.state is ItemState.needs_you and not ws.take_user_put(item.covers):
            result[item.key] = before
            continue
        try:
            checked = item.check(ws)
        except Exception as exc:
            result[item.key] = ItemStatus(
                key=item.key,
                state=ItemState.red,
                reason=f"check raised {type(exc).__name__}",
                spent_tokens=spent,
            )
            continue
        if checked.not_applicable:
            state = ItemState.not_applicable
        else:
            state = ItemState.green if checked.ok else ItemState.red
        result[item.key] = ItemStatus(
            key=item.key,
            state=state,
            reason=checked.reason,
            spent_tokens=spent,
            empty=checked.empty if state is not ItemState.red else "",
        )
    return result


_REF = re.compile(r"\{\{ref:[^}]*\}\}")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def no_unreferenced_digits(text: str, allowed: Callable[[str], bool]) -> CheckResult:
    """Fail on a number in ``text`` that is outside a ``{{ref:...}}`` and ``allowed`` rejects."""
    for number in _NUMBER.findall(_REF.sub(" ", text)):
        if not allowed(number):
            return CheckResult(False, f"number {number} is not taken from a computed value")
    return CheckResult(True)


def prose_numbers(text: str, names: Iterable[str] = (), typed: Iterable[str] = ()) -> CheckResult:
    """Fail on a research number an agent wrote in prose. A number inside a name that identifies
    an object (``names``: a column such as G3, a hypothesis such as H1, a node such as n01) names
    it and is not a result, and a number the researcher typed themselves (``typed``) is theirs.
    Every other number outside a ``{{ref:...}}`` fails."""
    for name in sorted({n for n in names if any(c.isdigit() for c in n)}, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text)
    theirs = {number for words in typed for number in _NUMBER.findall(words)}
    return no_unreferenced_digits(text, lambda number: number in theirs)


def references_resolve(refs: Iterable[str], known: set[str]) -> CheckResult:
    missing = sorted(set(refs) - known)
    if missing:
        return CheckResult(False, "unresolved references: " + ", ".join(missing))
    return CheckResult(True)
