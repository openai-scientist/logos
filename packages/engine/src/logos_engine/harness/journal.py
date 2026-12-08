"""The durable state of a harness step: workspace versions, contract status, decision log and
inbox. It is saved after every change, so a step that runs again after a pause, a crash or a
restart continues from it instead of redoing finished work."""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from pydantic import BaseModel, Field

from ..store import RunStore, write_atomic
from .actions import DecisionEntry, InboxItem
from .contract import ItemState, ItemStatus
from .host import HarnessHost

STATE = "harness"  # the name the step saves its state under
#: The most characters of the agent's last words a continuation keeps.
CONTINUATION_WORDS = 600
SNAPSHOT = "harness.json"  # the work step's final state, read by the review step


class AttemptNote(BaseModel):
    """What one finished repair task did to an item, shown to the item's next task."""

    attempt: int
    tools: list[str] = Field(default_factory=list)  # engine tools called, builtins excluded
    state_after: str
    reason_after: str = ""
    #: The agent's last ``cannot_repair`` reason and its finish note, those it gave.
    note: str = ""
    #: How the task ended when it did not finish (``turns``, ``time``, ``no_progress``); empty
    #: when it finished. Such a task leaves what follows to the next task of its item: the
    #: continuation, so the next task starts where it stopped instead of from the beginning.
    stopped: str = ""
    #: The objects the task wrote, with the version it left.
    written: dict[str, int] = Field(default_factory=dict)
    #: The calls the task made that were refused, each with what refused it.
    refusals: list[str] = Field(default_factory=list)
    #: The agent's last words, cut to ``CONTINUATION_WORDS`` characters.
    last_words: str = ""
    #: The items of the task still red when it ended, each with its reason.
    red: list[str] = Field(default_factory=list)


class StageReview(BaseModel):
    """The question at the end of the stage and what the researcher answered."""

    #: Times the researcher sent the stage back with a note.
    rounds: int = 0
    #: Every note the researcher gave, oldest first.
    notes: list[str] = Field(default_factory=list)
    #: What the agent answered to the last note it worked on; shown when the question comes again.
    reply: str = ""
    #: The researcher answered, or no question was due: nothing more is asked.
    closed: bool = False
    #: The researcher's own reply accepted the stage. Never set by an assumed answer.
    accepted: bool = False
    #: Notes the stage could not act on, as gaps for the hand-off.
    gaps: list[str] = Field(default_factory=list)
    #: What the researcher answered about each item the agent could not repair, by item key:
    #: ``left as a gap`` for an accept, else the note they gave.
    item_answers: dict[str, str] = Field(default_factory=dict)


class HarnessState(BaseModel):
    #: Every version of every workspace object. The step's saved state leaves it out: each put
    #: has its own file (``Journal.record_version``), counted by ``put_seq``. The final snapshot
    #: keeps it whole, for a step or a run that reads it.
    versions: dict[str, list[Any]] = Field(default_factory=dict)
    #: The number of puts whose version files the saved state counts.
    put_seq: int = 0
    user_puts: list[str] = Field(default_factory=list)
    status: dict[str, ItemStatus] = Field(default_factory=dict)
    entries: list[DecisionEntry] = Field(default_factory=list)
    inbox: list[InboxItem] = Field(default_factory=list)
    #: The number of the latest inbox item: an answered item leaves the inbox, so the next id
    #: counts on from here and never names an item twice.
    inbox_issued: int = 0
    prelude_done: bool = False
    #: Tokens one contract item may spend, fixed when the step first starts.
    allowance: int | None = None
    #: Tools each item's (or outcome's) repair tasks called, by item or outcome key.
    tried: dict[str, list[str]] = Field(default_factory=dict)
    #: Repair tasks finished, by item key, or by outcome key for a task of an outcome.
    attempts: dict[str, int] = Field(default_factory=dict)
    #: One note per finished repair task, by item or outcome key, oldest first.
    notes: dict[str, list[AttemptNote]] = Field(default_factory=dict)
    #: Tokens the repair tasks of each outcome spent, by outcome key. An item repaired alone
    #: keeps its own in its status.
    spent: dict[str, int] = Field(default_factory=dict)
    #: The repair task that started and has not ended: a rerun resumes it with the same inputs.
    pending: dict[str, Any] | None = None
    #: Red items whose last repair task queued an action for the away researcher, with the
    #: actions: they get no new task in this run, since only the researcher's answer can help.
    waiting: dict[str, list[str]] = Field(default_factory=dict)
    #: Red items a stage limit ended, with the limit in plain words: code left each as a gap of
    #: the stage, so it gets no further repair task and no question while it stays red.
    limited: dict[str, str] = Field(default_factory=dict)
    #: The reason of the agent's latest ``cannot_repair`` call in this stage; empty when its latest
    #: repair task did not give up. The next question to the researcher shows it.
    cannot_repair: str = ""
    #: Met items that held nothing and got their one task to fill them (or say why not).
    emptied: list[str] = Field(default_factory=list)
    review: dict[str, Any] | None = None
    stage_review: StageReview | None = None
    #: The scheduled unit that made each version, by object name and version number, for the
    #: versions a unit made.
    put_units: dict[str, dict[str, str]] = Field(default_factory=dict)
    #: The input key each derived object was last computed for, by name: a rerun computes again
    #: only an object whose inputs changed since.
    derived: dict[str, str] = Field(default_factory=dict)
    #: Seconds of the stage's active time (its wall time less the time a question waited for the
    #: researcher) that earlier runs of this step spent.
    active_s: float = 0.0
    #: The answer of each declared question asked in this step, by question key: a rerun neither
    #: asks it again nor writes the answer twice.
    answered: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: The calls of an action answered later (``HarnessTool.answer_later``) that wait for the
    #: researcher, by the id of their question in the inbox: the tool, its arguments and the
    #: action, so the approved call runs as it was made.
    later: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: What the agent decided in place of a question the researcher was not owed, one line each
    #: (what, why, how to reverse); the stage review lists them.
    decided: list[str] = Field(default_factory=list)


def _put_name(seq: int) -> str:
    """The name of the file of the ``seq``-th put. Not ``<name>.v<n>``: that is the name of a
    workspace object's own version file, which readers of a step's objects scan."""
    return f"{STATE}-put{seq}"


def _read_versions(load: Callable, state: HarnessState) -> bool:
    """Fill ``state.versions`` from the first ``state.put_seq`` version files; False when one is
    missing or unreadable (the state then cannot be trusted, as with an unreadable state file)."""
    versions: dict[str, list[Any]] = {}
    for seq in range(1, state.put_seq + 1):
        row = load(_put_name(seq))
        if row is None or "name" not in row:
            return False
        versions.setdefault(row["name"], []).append(row.get("value"))
    state.versions = versions
    return True


def new_pass(state: HarnessState) -> HarnessState:
    """Keep the workspace and completed decisions. A new run has its own attempts and gates."""
    status = {
        key: item.model_copy(
            update={"spent_tokens": 0}
            | ({"state": ItemState.red} if item.state is ItemState.needs_you else {})
        )
        for key, item in state.status.items()
    }
    return state.model_copy(
        update={
            "status": status,
            "allowance": None,
            "attempts": {},
            "spent": {},
            "pending": None,
            "waiting": {},
            "limited": {},
            "inbox": [],
            "later": {},
            "cannot_repair": "",
            "review": None,
            "stage_review": None,
            "active_s": 0.0,
        }
    )


def recover_checkpoint(prior: RunStore, current: RunStore, step: str) -> bool:
    """Seed a rerun from a complete journal checkpoint, with a fresh action and agent pass."""
    saved = prior.load_step_state(step, STATE)
    if saved is None:
        return False
    state = HarnessState.model_validate(saved)
    if "versions" not in saved and not _read_versions(
        lambda name: prior.load_step_state(step, name), state
    ):
        return False
    if not state.versions:
        return False
    data = new_pass(state).model_dump(mode="json")
    write_atomic(current.agent_state_path(step, STATE), json.dumps(data).encode("utf-8"))
    return True


class Journal:
    """Holds the state and saves it in the current step's directory after each change.

    A save takes ``lock``, the lock the workspace of the journal puts under: the state is read
    and written whole while no put changes it, so a save made on the event loop and one made by
    a put in a worker thread land in the order of the changes they hold."""

    def __init__(self, ctx: HarnessHost, state: HarnessState, *, persist: bool = True):
        """``persist=False`` keeps the state in memory only (a host with no step directory)."""
        self._ctx = ctx
        self.state = state
        self._persist = persist
        self.lock = threading.RLock()

    def __getstate__(self) -> dict[str, Any]:
        """A copy (``copy.deepcopy``, pickle) takes the state, not the lock."""
        state = dict(self.__dict__)
        del state["lock"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.lock = threading.RLock()

    @classmethod
    def open(cls, ctx: HarnessHost, seed: HarnessState | None = None) -> "Journal":
        """The state this step saved before it stopped, else ``seed``, else an empty one.

        The versions of the workspace are not in the saved state but in one file per put (see
        ``record_version``); the saved state counts them, so a file written after the last save
        is not read. A state saved with its versions inline (an earlier format), a ``seed`` and a
        state whose version files are missing keep their versions in memory and are written to
        version files here."""
        saved = ctx.load_step_state(STATE)
        state: HarnessState | None = None
        in_files = False
        if saved is not None:
            state = HarnessState.model_validate(saved)
            in_files = "versions" not in saved and _read_versions(ctx.load_step_state, state)
            if not in_files and "versions" not in saved:
                state = None
        if state is None:
            state = seed.model_copy(deep=True) if seed is not None else HarnessState()
        journal = cls(ctx, state)
        if not in_files:
            journal._write_versions()
        return journal

    def _write_versions(self) -> None:
        """Write every version held in memory to version files and count them."""
        seq = 0
        for name, versions in self.state.versions.items():
            for value in versions:
                seq += 1
                self._ctx.save_agent_state(_put_name(seq), {"name": name, "value": value})
        self.state.put_seq = seq

    def record_version(self, name: str, value: Any) -> None:
        """Write one put to its own file before the state that counts it is saved: a save is
        then never ahead of its versions, and its cost does not grow with the history. Call it
        under ``lock``, after the value was added to ``state.versions``."""
        self.state.put_seq += 1
        if self._persist:
            self._ctx.save_agent_state(
                _put_name(self.state.put_seq), {"name": name, "value": value}
            )

    def save(self) -> None:
        if self._persist:
            with self.lock:
                self._ctx.save_agent_state(
                    STATE, self.state.model_dump(mode="json", exclude={"versions"})
                )

    @contextmanager
    def changing(self) -> Iterator[HarnessState]:
        """Hold the lock while the event loop changes several fields of the state that belong
        together, then save: a put on a worker thread saves either none of the change or all of
        it. Never await inside: such a put waits for the lock."""
        with self.lock:
            yield self.state
            self.save()
