"""The durable state of a harness step: workspace versions, contract status, decision log and
inbox. It is saved after every change, so a step that runs again after a pause, a crash or a
restart continues from it instead of redoing finished work."""

import threading
from typing import Any

from pydantic import BaseModel, Field

from .actions import DecisionEntry, InboxItem
from .contract import ItemStatus
from .host import HarnessHost

STATE = "harness"  # the name the step saves its state under
SNAPSHOT = "harness.json"  # the work step's final state, read by the review step


class AttemptNote(BaseModel):
    """What one finished repair task did to an item, shown to the item's next task."""

    attempt: int
    tools: list[str] = Field(default_factory=list)  # engine tools called, builtins excluded
    state_after: str
    reason_after: str = ""
    #: The agent's last ``cannot_repair`` reason and its finish note, those it gave.
    note: str = ""


class StageReview(BaseModel):
    """The question at the end of the stage and what the researcher answered."""

    #: Times the researcher sent the stage back with a note.
    rounds: int = 0
    #: Every note the researcher gave, oldest first.
    notes: list[str] = Field(default_factory=list)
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
    versions: dict[str, list[Any]] = Field(default_factory=dict)
    user_puts: list[str] = Field(default_factory=list)
    status: dict[str, ItemStatus] = Field(default_factory=dict)
    entries: list[DecisionEntry] = Field(default_factory=list)
    inbox: list[InboxItem] = Field(default_factory=list)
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
        """The state this step saved before it stopped, else ``seed``, else an empty one."""
        saved = ctx.load_step_state(STATE)
        if saved is not None:
            return cls(ctx, HarnessState.model_validate(saved))
        return cls(ctx, seed.model_copy(deep=True) if seed is not None else HarnessState())

    def save(self) -> None:
        if self._persist:
            with self.lock:
                self._ctx.save_agent_state(STATE, self.state.model_dump(mode="json"))
