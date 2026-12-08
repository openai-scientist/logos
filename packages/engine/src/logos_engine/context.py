"""RunContext: everything a step may touch. Steps never see the store, HTTP or the outbox."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

from logos_contract import (
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
    ArtifactRef,
    DatasetImport,
    EnvelopeEntry,
    EnvelopeReceipt,
    EventClass,
    Finding,
    GateAnswer,
    InteractionMode,
    JobRequest,
    JobResult,
    ModelConfig,
    ModelRole,
    Models,
    PauseReason,
    ResearchProfile,
    ReviewCompleted,
    ReviewFindings,
    RevisionDiff,
    RevisionItem,
    RevisionResponse,
    RunCreateRequest,
    UnsealRequest,
    UnsealResult,
)
from logos_contract.activity import ContentPayload
from logos_contract.artifacts import ProjectViews
from pydantic import BaseModel, Field, SecretStr

from .answering import OptionSets
from .ask_text import (
    ASK_MAX_CHARS,
    IN_REPORT,
    YOURS_TAG,
    agent_text_problems,
    asks_more,
    capped,
    split_background,
)
from .budget import TokenBudget
from .host import DirectoryLogStore, claim
from .jobs import run_job
from .narrate import narrate
from .publish import PlatformClient, PlatformError
from .spec import OutputValue, SpecError
from .store import Assumption, RunStore, encode, open_prior, sha256, write_atomic

logger = logging.getLogger(__name__)


class RunInterrupted(Exception):
    """Raised by ``ctx.checkpoint()`` when the run must stop at once."""


class RunPaused(RunInterrupted):
    def __init__(self, reason: PauseReason):
        super().__init__(f"run paused: {reason.value}")
        self.reason = reason


class RunCancelled(RunInterrupted):
    pass


class AskLimitReached(RuntimeError):
    """The step has asked the researcher ``MAX_ASKS`` times already."""


class StepError(Exception):
    """A step failure with a stable error code (UPPER_SNAKE) for FailureInfo."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class RunControl:
    """Pause and cancel requests. Thread-safe: steps in worker threads read it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pause: PauseReason | None = None
        self._cancel = False

    def request_pause(self, reason: PauseReason = PauseReason.researcher) -> None:
        with self._lock:
            self._pause = reason

    def request_cancel(self) -> None:
        with self._lock:
            self._cancel = True

    def clear_pause(self) -> None:
        with self._lock:
            self._pause = None

    @property
    def cancelled(self) -> bool:
        return self._cancel

    @property
    def pause_reason(self) -> PauseReason | None:
        return self._pause

    def check(self) -> None:
        if self._cancel:
            raise RunCancelled("run cancelled")
        if self._pause is not None:
            raise RunPaused(self._pause)


class UsageMeter:
    """Token counts by role. The runner turns them into ``run.cost`` events. Every ``add`` also
    charges ``budget`` (the stage root), or ``to`` when the caller names a budget below it.
    ``cached_tokens`` is the part of the input the provider served from its cache: it is kept
    for reports and is not charged again."""

    def __init__(
        self,
        start: Mapping[str, Mapping[str, int]] | None = None,
        *,
        budget: TokenBudget | None = None,
    ):
        self._lock = threading.Lock()
        self._by_role: dict[str, dict[str, int]] = {
            role: dict(counts) for role, counts in (start or {}).items()
        }
        self.budget = budget
        #: Tokens charged on a call the provider reported no usage for (``assume``): in the usage
        #: the Platform meters, never in a budget, so a failed call cannot use up a part's room.
        self.assumed = 0
        #: Called after every ``add`` (any thread); the runner reports usage to the Platform.
        self.on_add: Callable[[], None] | None = None
        #: Called after ``assume`` with (role, tokens, bound); the run context records the activity.
        self.on_assumed: Callable[[str, int, str], None] | None = None

    def add(
        self,
        role: ModelRole | str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        *,
        to: TokenBudget | None = None,
        measured: bool = True,
    ) -> None:
        """Count one call. The budget is charged the fresh input and the output: input the
        provider served from its cache (``cached_tokens``) is part of the usage but not a new
        spend. ``measured=False`` is usage the provider did not report: the usage keeps it, no
        budget is charged, and ``assumed`` counts it apart."""
        name = ModelRole(role).value
        tokens_in, tokens_out = max(0, int(input_tokens)), max(0, int(output_tokens))
        cached = max(0, int(cached_tokens))
        with self._lock:
            counts = self._by_role.setdefault(
                name, {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
            )
            counts["input_tokens"] += tokens_in
            counts["output_tokens"] += tokens_out
            counts["cached_tokens"] = counts.get("cached_tokens", 0) + cached
            if not measured:
                self.assumed += tokens_in + tokens_out
        target = to or self.budget
        if target is not None and measured:
            target.charge(max(0, tokens_in - cached) + tokens_out)
        if self.on_add is not None:
            self.on_add()

    def assume(
        self, role: ModelRole | str, tokens: int, bound: str, *, to: TokenBudget | None = None
    ) -> None:
        """Charge tokens the provider did not report (``bound``: how they were bounded)."""
        name = ModelRole(role).value
        self.add(name, tokens, 0, to=to, measured=False)
        if self.on_assumed is not None:
            self.on_assumed(name, tokens, bound)

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {role: dict(counts) for role, counts in self._by_role.items()}

    @property
    def total(self) -> int:
        with self._lock:
            return sum(
                c.get("input_tokens", 0) + c.get("output_tokens", 0) for c in self._by_role.values()
            )


class BudgetGuard:
    """A model client that refuses a call once the stage budget is exhausted. A call that starts
    with a token left runs; the next one raises ``BudgetExhausted`` (the run limit binds) or
    ``StageCapReached`` (the stage cap binds). Everything else is the client's own."""

    def __init__(self, client: Any, budget: TokenBudget):
        self._client = client
        self._budget = budget
        complete = getattr(client, "complete", None)
        if complete is not None:
            self.complete = self._guard(complete)

    def _guard(self, complete: Callable[..., Any]) -> Callable[..., Any]:
        budget = self._budget
        if inspect.iscoroutinefunction(complete):

            @functools.wraps(complete)
            async def acomplete(*args: Any, **kwargs: Any) -> Any:
                budget.ensure_open()
                return await complete(*args, **kwargs)

            return acomplete

        @functools.wraps(complete)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            budget.ensure_open()
            return complete(*args, **kwargs)

        return guarded

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


@dataclass(frozen=True)
class Limits:
    max_auto_revisions: int


@dataclass(frozen=True)
class InputFile:
    ref: ArtifactRef
    path: Path


class PriorRun:
    """The prior run of a revision, read-only. A step output is readable only while that step is
    valid in the prior run (its outputs and upstream inputs still have their recorded hashes)."""

    def __init__(self, store: RunStore):
        self._store = store
        self._valid_steps: dict[str, bool] = {}  # the prior run is finished: one check per step

    @property
    def engine_run_id(self) -> str:
        return self._store.record.engine_run_id

    def exists(self, step_key: str, name: str) -> bool:
        return self._valid(step_key) and self._store.output_exists(step_key, name)

    def read_bytes(self, step_key: str, name: str) -> bytes:
        if not self._valid(step_key):
            raise FileNotFoundError(f"step {step_key!r} is not valid in run {self.engine_run_id}")
        return self._store.read_output(step_key, name)

    def read_text(self, step_key: str, name: str) -> str:
        return self.read_bytes(step_key, name).decode("utf-8")

    def read_json(self, step_key: str, name: str) -> Any:
        return json.loads(self.read_bytes(step_key, name))

    def _valid(self, step_key: str) -> bool:
        if step_key not in self._valid_steps:
            self._valid_steps[step_key] = (
                step_key in self._store.step_keys and self._store.valid(step_key) is not None
            )
        return self._valid_steps[step_key]


@dataclass(frozen=True)
class Revision:
    """What a revision run (``inputs.revision``) was asked to change. ``reused`` is true when steps
    of the prior run were adopted; ``prior`` is the prior run when it can be read."""

    findings: tuple[Finding, ...]
    notes: tuple[str, ...]
    reused: bool
    prior: PriorRun | None


def _open_prior(store: RunStore) -> PriorRun | None:
    prior = open_prior(store)
    return PriorRun(prior) if prior is not None else None


def _revision_of(store: RunStore, request: RunCreateRequest) -> Revision | None:
    if not request.inputs.revision:
        return None
    feedback = request.inputs.feedback
    notes = (item.note.strip() for item in feedback if item.note)
    return Revision(
        findings=tuple(f for item in feedback for f in item.findings),
        notes=tuple(n for n in notes if n),
        reused=store.record.revision_reused,
        prior=_open_prior(store),
    )


@dataclass
class Secrets:
    """Model and integration keys. Kept in memory only, never written to disk."""

    models: Models
    integrations: dict[str, SecretStr]


# (role, model config, usage meter, run settings) -> an LLM client of the engine's choosing.
# The settings are the engine's settings model for this run (see EngineSpec.settings_model).
ClientFactory = Callable[[ModelRole, ModelConfig, UsageMeter, Any], Any]
_T = TypeVar("_T")
#: File names of the review artifacts that ``publish_review`` and ``publish_revision`` upload.
REVIEW_FINDINGS_FILE = "review_findings.json"
REVISION_DIFF_FILE = "revision_diff.json"
REVISION_RESPONSE_FILE = "revision_response.json"
# (name, schema id, bytes, primary) -> the Platform artifact id. Bound by the runner.
Uploader = Callable[[str, str, bytes, bool], Awaitable[str]]
# (output name, bytes): delivers a declared output of the step now. Bound by the runner.
Deliverer = Callable[[str, bytes], Awaitable[None]]
MAX_ASKS = 3  # per step; the limit when the settings have no ``ask_limit``
ASKED_FILE = "asked.json"


class OptionFact(BaseModel):
    """One code-computed fact about an option: a trade-off the researcher weighs, and its source."""

    name: str
    value: str | float | int | None = None
    unit: str = ""
    ref: str = ""  # where the value comes from: a card, a column, a record


class AskOption(BaseModel):
    id: str
    label: str
    description: str = ""  # what happens if the researcher picks this option
    facts: list[OptionFact] = Field(default_factory=list)  # computed by code, never by a model
    source_refs: list[str] = Field(default_factory=list)
    strategy: str = ""  # how the option was built, when options come from different strategies
    #: What choosing this option decides in the researcher's name; read by ``decisions.record``
    #: and never sent with the question. Empty when it decides nothing only they may own.
    sets: list[OptionSets] = Field(default_factory=list, exclude=True)


class Answer(BaseModel):
    option_id: str
    label: str
    text: str  # what the researcher typed; empty unless they chose ``other``
    by: Literal["researcher", "agent", "code"]
    #: What the researcher sent with the answer beyond a choice (a step's own decisions, such as
    #: edits to what it showed); empty when they only chose.
    params: dict[str, Any] = Field(default_factory=dict)
    #: The id of the gate the researcher answered; empty for an answer no gate carried.
    gate_id: str = ""
    #: What the option they chose decides (``AskOption.sets``); empty for their own words.
    sets: list[OptionSets] = Field(default_factory=list)

    def ref(self, scope: str = "") -> str:
        """The id a decision cites as standing on this answer: the gate it answered, else
        ``answer:<scope>:<option>``. Empty unless the researcher gave it."""
        if self.by != "researcher":
            return ""
        return f"gate:{self.gate_id}" if self.gate_id else f"answer:{scope}:{self.option_id}"


# (question, options shown, recommended id, why, the answer) -> writes one decision log line.
AnswerLog = Callable[[str, list[AskOption], str, str, Answer], None]

OTHER_OPTION = AskOption(
    id="other",
    label="None of these: type the answer",
    description="Write your own answer in your own words.",
)
WHY_LABEL = "Why you are asked"
#: The option that types an answer also asks more: a typed text that is a question goes to the
#: agent, which answers it, and the same decision is asked again.
TYPE_OR_ASK_LABEL = "Type your answer or ask more"
TYPE_OR_ASK_DOES = "Write your answer; a question gets an answer and this decision is asked again."
#: The engines whose gates do not take a typed question: their gates are matched by option ids.
NO_ASK_MORE = frozenset({"writing"})
#: How many times one ask is put again after the researcher's question.
ASK_MORE_ROUNDS = 3
ASKED_LABEL = "You asked: "
ANSWER_LABEL = "The agent answers: "


def without_repeated_why(prompt: str) -> str:
    """The gate prompt with its last block (the ``WHY_LABEL`` line, in any language) dropped when
    the text after its label is the text after a label earlier in the prompt: a text is shown
    once."""
    head, sep, last = prompt.rpartition("\n\n")
    why = last.partition(": ")[2].strip()
    if not sep or not why:
        return prompt
    if any(line.partition(": ")[2].strip() == why for line in head.splitlines()):
        return head
    return prompt


@dataclass(frozen=True)
class Shown:
    """A question as the gate shows it: the prompt (the question and why it is asked), every
    option with ``other`` last, and the topic label. The option ids are those of code."""

    prompt: str
    options: list[AskOption]
    header: str


class Presenter(Protocol):
    """How a question reads at the gate in the researcher's language. What the run stores keeps
    the words of code: only the words shown change, never an option id."""

    async def present(
        self, ctx: RunContext, question: str, options: list[AskOption], why: str, header: str
    ) -> Shown: ...

    def gate(self, prompt: str) -> str:
        """The prompt of an artifact-review gate, which has no options, in the language."""
        ...


class AsWritten:
    """The question as code wrote it, in English."""

    def gate(self, prompt: str) -> str:
        return prompt

    async def present(
        self, ctx: RunContext, question: str, options: list[AskOption], why: str, header: str
    ) -> Shown:
        return Shown(question, [*options, OTHER_OPTION], header)


# (gate prompt, options with ``other``, default option id, header) -> the researcher's answer.
# Bound by the runner, together with a call that closes the gate once the answer is stored.
Asker = Callable[
    [str, list[AskOption], str, str, dict[str, Any] | None, str], Awaitable[GateAnswer]
]


class RunContext:
    def __init__(
        self,
        *,
        engine_key: str,
        store: RunStore,
        request: RunCreateRequest,
        secrets: Secrets,
        client_factory: ClientFactory,
        control: RunControl,
        usage: UsageMeter,
        budget: TokenBudget,
        settings: Any,
        limits: Limits,
        inputs: list[InputFile],
        history: list[InputFile] | None = None,
        max_loops: dict[tuple[str, str], int] | None = None,
        researcher_decisions: frozenset[str] = frozenset(),
    ):
        self._engine_key = engine_key
        self.researcher_decisions = researcher_decisions
        self._max_loops = max_loops or {}
        self._store = store
        self._secrets = secrets
        self._factory = client_factory
        self._control = control
        self._clients: dict[ModelRole, Any] = {}
        self._written: dict[str, str] = {}
        self._deps: dict[str, str] = {}
        self.request = request
        self.usage = usage
        usage.on_assumed = self._usage_assumed
        self.budget = budget  # the stage root: tasks and agents take children
        self.settings = settings  # the engine's settings model, merged with EngineBaseSettings
        self.limits = limits
        self.inputs = inputs
        self.history = history or []  # superseded outputs of a sent-back stage, in request order
        #: Set only for a revision run; rebuilt from the request and the run record on a restart.
        self.revision = _revision_of(store, request)
        self.step_key = ""
        self.new_assumptions: list[Assumption] = []
        self._uploader: Uploader | None = None
        self._platform: PlatformClient | None = None
        self._deliverer: Deliverer | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._asker: Asker | None = None
        self._presenter: Presenter = AsWritten()
        self._own_columns: Callable[[], list[str]] | None = None
        self._ask_context: Callable[[], dict[str, Any]] | None = None
        self._ask_close: Callable[[], None] | None = None
        #: The id of the gate the last answered ask was put through; the runner sets it.
        self.last_gate_id = ""
        #: The researcher's answers this process received, by the id of the gate each was given at:
        #: what a ``gate:`` ref of a record is checked against.
        self.gate_answers: dict[str, Answer] = {}
        self._answer_log: AnswerLog | None = None
        self._ask_lock = asyncio.Lock()  # one question at a time: a run has one open gate
        #: Seconds this process's questions waited for an answer: the stage clock leaves them out.
        self.gate_wait_s = 0.0
        self._asked = 0
        self._keys: dict[str, int] = {}
        self._keys_lock = threading.Lock()
        #: Digest of each content item sent, by (scope, key); read from the event log on first use.
        self._content_sent: dict[tuple[str, str], str] | None = None

    def passes_left(self, target: str) -> int:
        """Passes the back edge from the current step to ``target`` still has. A gate offers a
        send-back option only while this is above 0: past it the runner continues forward."""
        allowed = self._max_loops.get((self.step_key, target), 0)
        return max(0, allowed - self._store.record.loops.get(f"{self.step_key}->{target}", 0))

    def bind_uploader(
        self,
        uploader: Uploader,
        loop: asyncio.AbstractEventLoop,
        deliverer: Deliverer | None = None,
    ) -> None:
        """Runner only: where ``upload`` sends artifacts, where ``deliver`` sends outputs, and the
        loop that owns the HTTP client."""
        self._uploader = uploader
        self._deliverer = deliverer
        self._loop = loop

    def bind_platform(self, platform: PlatformClient) -> None:
        """Runner only: the Platform client that ``run_job`` submits and polls through."""
        self._platform = platform

    def bind_asker(self, asker: Asker, close: Callable[[], None]) -> None:
        """Runner only: how ``ask`` opens a question gate and waits, and how it closes it."""
        self._asker = asker
        self._ask_close = close

    def bind_presenter(self, presenter: Presenter) -> None:
        """Runner only: how a question reads at the gate in the run's language."""
        self._presenter = presenter

    def present_gate(self, prompt: str) -> str:
        """Runner only: the prompt of an artifact-review gate in the run's language."""
        return self._presenter.gate(prompt)

    def bind_own_columns(self, names: Callable[[], list[str]] | None) -> None:
        """Harness steps: where a stage that builds the data's description reads the column names
        it holds in its own workspace, which no input of the run carries."""
        self._own_columns = names

    def bind_ask_context(self, context: Callable[[], dict[str, Any]] | None) -> None:
        """Harness steps: where the answer to a question the researcher types at a gate reads what
        the stage holds beyond that one question (its plan and its hypotheses)."""
        self._ask_context = context

    def ask_context(self) -> dict[str, Any]:
        """The plan and hypotheses the stage binds; empty when it binds none."""
        return {} if self._ask_context is None else dict(self._ask_context())

    def own_columns(self) -> list[str]:
        """The column names the stage holds in its workspace; empty when it binds none."""
        return [] if self._own_columns is None else list(self._own_columns())

    def bind_answer_log(self, log: AnswerLog | None) -> None:
        """Harness steps: a call that records each newly settled answer in the step's decision log.
        A stored answer that a rerun replays is not passed to it again."""
        self._answer_log = log

    # -- run facts ----------------------------------------------------------------------

    @property
    def engine_key(self) -> str:
        return self._engine_key

    @property
    def run_id(self) -> str:
        return self._store.record.engine_run_id

    @property
    def attempt(self) -> int:
        return self._store.record.attempt

    @property
    def mode(self) -> InteractionMode:
        return self._store.record.mode

    @property
    def profile(self) -> ResearchProfile:
        return self.request.profile

    @property
    def language(self) -> str:
        """The language the researcher reads and writes ("en" or "vi")."""
        return self.request.language

    @property
    def params(self) -> dict[str, Any]:
        return self.request.inputs.params

    @property
    def integrations(self) -> Mapping[str, SecretStr]:
        return self._secrets.integrations

    def input(self, schema_id: str) -> InputFile | None:
        return next((i for i in self.inputs if i.ref.schema_id == schema_id), None)

    def llm(self, role: ModelRole | str = ModelRole.stage) -> Any:
        """The client for ``stage`` or ``review``, built once per run by the engine's factory."""
        role = ModelRole(role)
        if role not in self._clients:
            config = getattr(self._secrets.models, role.value)
            client = self._factory(role, config, self.usage, self.settings)
            bind = getattr(client, "bind_checkpoint", None)
            if callable(bind):
                bind(self.checkpoint)  # a pause stops a call between its tries
            self._clients[role] = BudgetGuard(client, self.budget)
        return self._clients[role]

    def llm_tools(self, role: ModelRole | str = ModelRole.stage) -> Any:
        """The ``role`` client as a tool-calling LLM (``agent.ToolCallingLLM``), for agents.
        Raises ``SpecError`` when the engine's client factory builds a client without it."""
        client = self.llm(role)
        complete = getattr(client, "complete", None)
        try:
            params = list(inspect.signature(complete).parameters) if complete else []
        except (TypeError, ValueError):
            params = []
        if len(params) < 2:
            raise SpecError(
                f"engine {self._engine_key!r}: the {ModelRole(role).value} client has no "
                "complete(messages, tools); an agent step needs a tool-calling client"
            )
        return client

    # -- step lifecycle (runner only) ---------------------------------------------------

    def begin(self, step_key: str) -> None:
        self.step_key = step_key
        self._written = {}
        self._deps = {}
        self.new_assumptions = []
        self._asked = 0
        self._keys = {}

    @property
    def written(self) -> dict[str, str]:
        return self._written

    @property
    def dependencies(self) -> dict[str, str]:
        return self._deps

    # -- outputs ------------------------------------------------------------------------

    def write(self, name: str, value: OutputValue) -> None:
        """Save an output of this step now; it is part of the step even if the step returns
        a different StepResult.outputs."""
        self._written[name] = self._store.write_output(self.step_key, name, value)

    def read_bytes(self, step_key: str, name: str) -> bytes:
        """Read an output of any step. The hash is recorded so the step reruns when it changes."""
        data = self._store.read_output(step_key, name)
        self._deps[f"{step_key}/{name}"] = sha256(data)
        return data

    def read_written(self, name: str) -> bytes:
        """Read back an output this step has written. It records no dependency: a step never
        depends on its own output. A name this step did not write is refused."""
        if name not in self._written:
            raise KeyError(f"{name!r} was not written by step {self.step_key!r}")
        return self._store.read_output(self.step_key, name)

    def read_text(self, step_key: str, name: str) -> str:
        return self.read_bytes(step_key, name).decode("utf-8")

    def read_json(self, step_key: str, name: str) -> Any:
        return json.loads(self.read_bytes(step_key, name))

    def exists(self, step_key: str, name: str) -> bool:
        return self._store.output_exists(step_key, name)

    async def upload(
        self, name: str, schema_id: str, body: OutputValue, primary: bool = False
    ) -> str:
        """Upload an artifact now and return its Platform id (for async steps). The schema must be
        ``<engine_key>.*`` or a contract schema. Repeating the call with the same name and body
        returns the same id."""
        uploader = self._require_uploader()
        self.checkpoint()
        return await uploader(name, schema_id, encode(body), primary)

    def upload_blocking(
        self, name: str, schema_id: str, body: OutputValue, primary: bool = False
    ) -> str:
        """``upload`` for sync steps (run in a worker thread); never call it from async code."""
        return self._blocking(self.upload(name, schema_id, body, primary))

    async def run_job(
        self,
        request: JobRequest,
        *,
        poll_seconds: float = 5.0,
        timeout_seconds: float,
        fresh: bool = False,
        on_offline: Literal["pause", "fail"] = "pause",
        queued_timeout_seconds: float | None = None,
    ) -> JobResult:
        """Run a job on the runner and wait for it. The job id is saved in the step directory
        before the first poll, so a resumed step waits for the same job instead of submitting
        again; ``fresh`` submits a new job instead (a retry after a failed one). A wait past
        ``timeout_seconds`` returns a ``failed_technical`` result; it counts from the moment a
        runner claims the job, and a job still queued waits up to ``queued_timeout_seconds`` (no
        bound when None). When no runner is online the run pauses, or with ``on_offline="fail"``
        the result is ``failed_technical`` with ``logos_engine.jobs.NO_RUNNER`` at once."""
        if self._platform is None:
            raise RuntimeError("run_job is only available while a run is being driven")
        return await run_job(
            self._platform,
            self._store.step_dir(self.step_key),
            request,
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            checkpoint=self.checkpoint,
            request_pause=self._control.request_pause,
            fresh=fresh,
            on_offline=on_offline,
            queued_timeout_seconds=queued_timeout_seconds,
        )

    def run_job_blocking(
        self,
        request: JobRequest,
        *,
        poll_seconds: float = 5.0,
        timeout_seconds: float,
        fresh: bool = False,
        on_offline: Literal["pause", "fail"] = "pause",
        queued_timeout_seconds: float | None = None,
    ) -> JobResult:
        """``run_job`` for sync steps (run in a worker thread); never call it from async code."""
        return self._blocking(
            self.run_job(
                request,
                poll_seconds=poll_seconds,
                timeout_seconds=timeout_seconds,
                fresh=fresh,
                on_offline=on_offline,
                queued_timeout_seconds=queued_timeout_seconds,
            )
        )

    async def import_dataset(self, body: DatasetImport) -> ArtifactRef:
        """Import a public dataset into this run through the Platform; returns its artifact."""
        platform = self._require_platform("import_dataset")
        self.checkpoint()
        return await platform.import_dataset(body)

    def import_dataset_blocking(self, body: DatasetImport) -> ArtifactRef:
        """``import_dataset`` for sync steps (run in a worker thread); never call it from async
        code."""
        return self._blocking(self.import_dataset(body))

    async def envelope_post(self, entry: EnvelopeEntry) -> EnvelopeReceipt:
        """Put one program result into the Platform's envelope; ``EnvelopeRefused`` on a 409."""
        platform = self._require_platform("envelope_post")
        self.checkpoint()
        return await platform.post_envelope(entry)

    def envelope_post_blocking(self, entry: EnvelopeEntry) -> EnvelopeReceipt:
        """``envelope_post`` for sync steps (run in a worker thread); never call it from async
        code."""
        return self._blocking(self.envelope_post(entry))

    async def unseal(self, request: UnsealRequest) -> UnsealResult:
        """Ask the Platform to release every result of a lock at once; ``EnvelopeRefused`` on a
        409."""
        platform = self._require_platform("unseal")
        self.checkpoint()
        return await platform.unseal(request)

    def unseal_blocking(self, request: UnsealRequest) -> UnsealResult:
        """``unseal`` for sync steps (run in a worker thread); never call it from async code."""
        return self._blocking(self.unseal(request))

    async def project_view(self) -> ProjectViews | None:
        """The project's records as they stand now (read only); None when no Platform is bound
        or it cannot be reached, so the caller falls back to the frozen copy."""
        if self._platform is None:
            return None
        self.checkpoint()
        try:
            return await self._platform.project_view()
        except PlatformError:
            return None

    def project_view_blocking(self) -> ProjectViews | None:
        """``project_view`` for sync steps (run in a worker thread); never call it from async
        code."""
        if self._platform is None or self._loop is None:
            return None
        return self._blocking(self.project_view())

    async def download(self, ref: ArtifactRef) -> bytes:
        """The bytes of a Platform artifact, checked against its sha256."""
        platform = self._require_platform("download")
        return await platform.download(ref.download_url, ref.sha256)

    def download_blocking(self, ref: ArtifactRef) -> bytes:
        """``download`` for sync steps (run in a worker thread); never call it from async code."""
        return self._blocking(self.download(ref))

    def _require_platform(self, what: str) -> PlatformClient:
        if self._platform is None:
            raise RuntimeError(f"{what} is only available while a run is being driven")
        return self._platform

    async def deliver(self, name: str) -> None:
        """Upload ``name``, an output this step wrote with ``write``, now instead of when the step
        ends, so a viewer sees it while the step runs. It goes up as a delivered output does:
        each new content of the name as its next version, content its last upload carried not
        again. An upload the Platform cannot take does not stop the step; the output goes up
        when it is delivered next. The run's primary artifact goes up only when it publishes."""
        if name not in self._written:
            raise StepError("OUTPUT_NOT_WRITTEN", f"{name!r} is not an output this step wrote")
        if self._deliverer is None:
            raise RuntimeError("deliver is only available while a run is being driven")
        self.checkpoint()
        await self._deliverer(name, self._store.read_output(self.step_key, name))

    def deliver_blocking(self, name: str) -> None:
        """``deliver`` for sync steps (run in a worker thread); never call it from async code."""
        self._blocking(self.deliver(name))

    def _blocking(self, call: Coroutine[Any, Any, _T]) -> _T:
        if self._loop is None:
            call.close()
            raise RuntimeError("upload is only available while a run is being driven")
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            # waiting here would hold the very loop the call needs: the run would hang for ever
            call.close()
            raise RuntimeError("a blocking call was made on the run's own event loop")
        return asyncio.run_coroutine_threadsafe(call, self._loop).result()

    def _require_uploader(self) -> Uploader:
        if self._uploader is None:
            raise RuntimeError("upload is only available while a run is being driven")
        return self._uploader

    # -- reporting ----------------------------------------------------------------------

    def emit(
        self,
        activity_type: str,
        payload: dict[str, Any],
        summary: str | None = None,
        *,
        check: bool = True,
    ) -> None:
        """An engine-specific activity event; the type must start with ``<engine_key>.``.
        ``check=False`` records it without the checkpoint (the agent loop checks at its own safe
        points, so a pause never drops finished work)."""
        if not activity_type.startswith(self._engine_key + "."):
            raise ValueError(f"activity type must start with {self._engine_key + '.'!r}")
        if check:
            self.checkpoint()
        self._record_activity(activity_type, payload, summary)

    # -- content events -----------------------------------------------------------------

    def content(self, payload: ContentPayload, *, step_key: str | None = None) -> None:
        """Send one content event, ``<engine_key>.<payload.KIND>``: what the run found, as soon
        as it exists. Unlike ``emit`` it never pauses the run and never raises: a content event
        that cannot be sent is logged and left out. An item already sent with the same payload
        (same ``scope`` and ``key``) is not sent again; a changed one replaces it."""
        try:
            body = payload.model_dump(mode="json", by_alias=True, exclude_none=True)
            slot, digest = (payload.scope, payload.key), sha256(encode(body))
            sent = self._sent_content()
            if sent.get(slot) == digest:
                return
            self._record_activity(
                f"{self._engine_key}.{payload.KIND}",
                body,
                narrate(self, f"content.{payload.KIND}", f"{payload.KIND}: {payload.key}")[:240],
                step_key=step_key,
            )
            sent[slot] = digest
        except Exception:  # noqa: BLE001 - a content event never fails the run
            logger.exception("content event %s was not sent", payload.KIND)

    def _sent_content(self) -> dict[tuple[str, str], str]:
        """What this run already sent, rebuilt from its event log after a restart."""
        if self._content_sent is None:
            sent: dict[tuple[str, str], str] = {}
            prefix = f"{self._engine_key}."
            for event in self._store.events(0, 10**9):
                if event.event_class != EventClass.activity or not event.type.startswith(prefix):
                    continue
                scope, key = event.payload.get("scope"), event.payload.get("key")
                if not isinstance(scope, str) or not isinstance(key, str):
                    continue
                sent[(scope, key)] = sha256(encode(event.payload))
            self._content_sent = sent
        return self._content_sent

    def note_revision_reused(self, prior_id: str, objects: int) -> None:
        """The step goes on from the workspace of the run this revision answers, not from a copy
        of its finished steps: the record says the work was reused and one event tells the
        researcher, as it does when finished steps are copied. ``objects`` counts what was kept."""
        self._store.update(revision_reused=True)
        findings = sum(len(item.findings) for item in self.request.inputs.feedback)
        self._record_activity(
            f"{self._engine_key}.run_revising",
            {
                "prior_engine_run_id": prior_id,
                "steps": [],
                "workspace_objects": objects,
                "findings": findings,
            },
            narrate(
                self,
                "run_revising_workspace",
                f"Revising from run {prior_id}: its workspace is reused; "
                f"{findings} finding(s) to address",
                count=objects,
                findings=findings,
            ),
        )

    def _usage_assumed(self, role: str, tokens: int, bound: str) -> None:
        """Tell the researcher that unreported usage was charged (from any client thread)."""
        self._record_activity(
            f"{self._engine_key}.usage.assumed",
            {"role": role, "tokens": tokens, "bound": bound},
            narrate(
                self,
                "usage.assumed",
                f"The provider reported no usage; {tokens} tokens were charged ({bound}).",
                tokens=tokens,
            ),
        )

    def _record_activity(
        self,
        activity_type: str,
        payload: dict[str, Any],
        summary: str | None,
        *,
        step_key: str | None = None,
    ) -> None:
        self._store.append_event(
            activity_type,
            klass=EventClass.activity,
            payload=payload,
            phase=self._store.record.phase,
            step_key=step_key or self.step_key,
            actor=self._engine_key,
            summary=summary or str(payload.get("summary") or activity_type),
        )

    def review_completed(
        self, round: int, passed: bool, artifact_id: str | None, error: str | None = None
    ) -> None:
        """The contract's ``review.completed`` lifecycle event: ``artifact_id`` is the uploaded
        findings artifact (None when the review failed, with ``error`` set)."""
        payload = ReviewCompleted(
            round=round, passed=passed, artifact_id=artifact_id, error=error
        ).model_dump(mode="json")
        self.checkpoint()
        self._store.append_event(
            "review.completed",
            payload=payload,
            phase=self._store.record.phase,
            step_key=self.step_key,
        )

    async def publish_review(
        self,
        round: int,
        draft: tuple[str, str, OutputValue],
        findings: Sequence[Finding],
        passed: bool,
        error: str | None = None,
        incomplete: str | None = None,
    ) -> str:
        """Publish one review: upload the draft ``(name, schema id, body)``, the findings that
        name it (``reviewed_artifact_id``; an anchor without an artifact gets the draft) and the
        ``review.completed`` event. Returns the id of the findings artifact. ``error`` marks a
        review that could not be completed; the findings then say what was inspected.
        ``incomplete`` is why the review did not run to its end, carried on the findings so an
        empty list is not read as a clean review."""
        draft_id = await self.upload(*draft)
        report = ReviewFindings(
            round=round,
            reviewed_artifact_id=draft_id,
            reviewer_model=self.request.models.review.model,
            findings=[
                f
                if f.anchor.artifact_id
                else f.model_copy(
                    update={"anchor": f.anchor.model_copy(update={"artifact_id": draft_id})}
                )
                for f in findings
            ],
            passed=passed,
            incomplete=incomplete,
        )
        findings_id = await self.upload(
            REVIEW_FINDINGS_FILE, REVIEW_FINDINGS, report.model_dump(mode="json")
        )
        self.review_completed(round, passed and error is None, findings_id, error)
        return findings_id

    async def publish_revision(
        self,
        round: int,
        before_id: str,
        after_id: str,
        diff: str,
        response: Sequence[RevisionItem],
    ) -> None:
        """Publish a revision of the round: the unified ``diff`` between the two uploaded drafts
        and the answer to each finding. Upload the two drafts first (``upload``)."""
        wire = RevisionDiff(
            round=round, artifact_before=before_id, artifact_after=after_id, patch=diff
        )
        answer = RevisionResponse(
            round=round,
            artifact_before=before_id,
            artifact_after=after_id,
            items=list(response),
        )
        await self.upload(REVISION_DIFF_FILE, REVISION_DIFF, wire.model_dump(mode="json"))
        await self.upload(REVISION_RESPONSE_FILE, REVISION_RESPONSE, answer.model_dump(mode="json"))

    def publish_review_blocking(
        self,
        round: int,
        draft: tuple[str, str, OutputValue],
        findings: Sequence[Finding],
        passed: bool,
        error: str | None = None,
    ) -> str:
        """``publish_review`` for sync steps (run in a worker thread)."""
        return self._blocking(self.publish_review(round, draft, findings, passed, error))

    def publish_revision_blocking(
        self,
        round: int,
        before_id: str,
        after_id: str,
        diff: str,
        response: Sequence[RevisionItem],
    ) -> None:
        """``publish_revision`` for sync steps (run in a worker thread)."""
        self._blocking(self.publish_revision(round, before_id, after_id, diff, response))

    def assume(self, question: str, options: list[str], default: str, reason: str) -> str:
        """Record a question the run does not wait for and return the default."""
        if options and default not in options:
            raise ValueError("default must be one of the options")
        item = Assumption(
            step=self.step_key,
            attempt=self.attempt,
            question=question,
            options=options,
            default=default,
            reason=reason,
        )
        if self._store.add_assumption(item):
            self.new_assumptions.append(item)
            self.emit(
                f"{self._engine_key}.assumption",
                {"question": question, "default": default, "reason": reason},
                summary=narrate(
                    self,
                    "assumption",
                    f"Assumed {default!r} for: {question}",
                    default=default,
                    question=question,
                ),
            )
        return default

    # -- asking the researcher ----------------------------------------------------------

    def ask(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
        sealed: bool = False,
        header: str = "",
        data: dict[str, Any] | None = None,
        action: str = "",
        yours: bool = False,
        held: Sequence[str] | None = None,
        as_written: bool = False,
        preserve_prompt: bool = False,
        cite_ids: Collection[str] = (),
    ) -> Answer:
        """``ask_async`` for sync steps (run in a worker thread); never call it from async code."""
        return self._blocking(
            self.ask_async(
                question,
                options,
                recommended,
                why,
                counted=counted,
                sealed=sealed,
                header=header,
                data=data,
                action=action,
                yours=yours,
                held=held,
                as_written=as_written,
                preserve_prompt=preserve_prompt,
                cite_ids=cite_ids,
            )
        )

    @property
    def translates(self) -> bool:
        """Whether the words of a question are rewritten in the researcher's language before the
        gate shows them; when not, the words an agent wrote go out as written."""
        return not isinstance(self._presenter, AsWritten)

    def text_problems(
        self,
        question: str,
        options: Sequence[AskOption],
        why: str,
        held: Sequence[str],
        cite_ids: Collection[str] = (),
    ) -> list[str]:
        """What keeps the words an agent wrote for the researcher from going out: a number that is
        not in ``held`` (the values of the workspace and the question's own data) or in a sentence
        that cites one of ``cite_ids``, a prompt too
        long for the gate, and, when nothing translates it, a language other than the run's."""
        return agent_text_problems(
            [
                question,
                why,
                *(f"{o.label} {o.description}" for o in options),
            ],
            held,
            shown=split_background(question)[0],
            language=None if self.translates else self.language,
            cite_ids=cite_ids,
        )

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
        sealed: bool = False,
        header: str = "",
        data: dict[str, Any] | None = None,
        action: str = "",
        yours: bool = False,
        held: Sequence[str] | None = None,
        as_written: bool = False,
        preserve_prompt: bool = False,
        cite_ids: Collection[str] = (),
    ) -> Answer:
        """Ask the researcher to pick one of 2 or 3 ``options`` (the engine adds ``other`` and
        the option that asks more). The prompt shows the part of ``question`` before its
        background line, at most ``ASK_MAX_CHARS`` characters; ``yours`` adds the mark that the
        decision is the researcher's alone. ``held`` is given when an agent wrote the words: the
        texts that hold the values the question may state. The words then pass the one gate of
        student-facing text (``text_problems``) or the call raises ``ValueError`` saying why;
        code that built the question leaves ``held`` out.
        ``recommended`` is the id of the agent's own pick; ``why`` says why it is unsure;
        ``header`` is a short topic label the researcher sees above the question; ``data`` is
        what the gate carries beside the words (``Gate.data``); ``action`` names what the
        question decides (``Gate.action``).

        ``preserve_prompt`` keeps every line of a code-built review visible. Only catalog
        translations apply, with no model rewrite or display length limit.

        A ``sealed`` ask keeps ``recommended`` from the researcher so the answer is independent of
        it: the question event and the gate carry no recommendation (the gate default is
        ``other``), and the pick is stored by code and shown only in the event and journal line
        written after the answer is stored.

        In light mode a question gate opens inside the step and the call waits for the answer. In
        auto mode researcher decisions still open gates. Other questions use the recommended
        option and record an assumption.
        Questions and answers are stored in the step directory, so a rerun of the step gets the
        stored answer and never asks twice. Raises ``ValueError`` for bad options and
        ``AskLimitReached`` after ``MAX_ASKS`` counted asks in the step. ``MAX_ASKS`` bounds the
        questions an agent chooses to ask; the permission the researcher's own settings require
        before an action is not counted, because a limit on it would refuse the action."""
        ids = [o.id for o in options]
        if not 2 <= len(ids) <= 3:
            raise ValueError(f"options must hold 2 or 3 entries, not {len(ids)}")
        if len(set(ids)) != len(ids) or OTHER_OPTION.id in ids:
            raise ValueError(
                f"options need unique ids, none of them {OTHER_OPTION.id!r} (the engine adds it)"
            )
        if recommended not in ids:
            raise ValueError("recommended must be the id of one of the options")
        if held is not None and (
            found := self.text_problems(question, options, why, held, cite_ids)
        ):
            raise ValueError("; ".join(found))
        async with self._ask_lock:
            n = self._asked
            entries = self._read_asked()
            spent = sum(e.get("counted", True) for e in entries[:n])
            if counted and spent >= getattr(self.settings, "ask_limit", MAX_ASKS):
                raise AskLimitReached("limit reached: decide and say so in your output")
            self._asked += 1
            fresh = n >= len(entries) or entries[n]["question"] != question
            if fresh:
                entries = [
                    *entries[:n],
                    {
                        "question": question,
                        "options": [o.model_dump() for o in options],
                        "recommended": recommended,
                        "why": why,
                        "counted": counted,
                        "sealed": sealed,
                        "answer": None,
                    },
                ]
                self._write_asked(entries)
            entry = entries[n]
            required = action in self.researcher_decisions
            if required and (entry.get("answer") or {}).get("by") != "researcher":
                entry["answer"] = None
            if self.mode == InteractionMode.auto and not required and entry.get("assumption"):
                return Answer.model_validate(entry["assumption"])
            if entry["answer"] is None:
                asked_at = time.monotonic()
                try:
                    answer = await self._settle_ask(
                        question,
                        options,
                        recommended,
                        why,
                        fresh,
                        sealed,
                        header,
                        data,
                        action,
                        yours,
                        as_written,
                        preserve_prompt,
                    )
                finally:
                    self.gate_wait_s += time.monotonic() - asked_at
                if self.mode == InteractionMode.auto and not required:
                    entry["assumption"] = answer.model_dump()
                    self._write_asked(entries)
                    if self._answer_log is not None:
                        self._answer_log(question, options, recommended, why, answer)
                    return answer
                entry["answer"] = answer.model_dump()
                self._write_asked(entries)
                if answer.by == "researcher" and self._ask_close is not None:
                    self._ask_close()  # the answer is stored: now the gate may go
                if self._answer_log is not None:
                    self._answer_log(question, options, recommended, why, answer)
                # no checkpoint here: a pause must not lose the record of an answer already stored
                self._record_activity(
                    f"{self._engine_key}.ask_user_answered",
                    {
                        "question": question,
                        **answer.model_dump(),
                        **({"recommended": recommended} if sealed else {}),
                    },
                    narrate(
                        self,
                        f"ask_user_answered.{answer.by}",
                        f"Answered by the {answer.by}: {answer.label}",
                        label=answer.label,
                    ),
                )
            return Answer.model_validate(entry["answer"])

    async def _settle_ask(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        fresh: bool,
        sealed: bool,
        header: str = "",
        data: dict[str, Any] | None = None,
        action: str = "",
        yours: bool = False,
        as_written: bool = False,
        preserve_prompt: bool = False,
    ) -> Answer:
        labels = {o.id: o.label for o in options}
        if fresh:
            shown = {} if sealed else {"recommended": recommended}
            self.emit(
                f"{self._engine_key}.ask_user",
                {
                    "question": question,
                    "options": [o.model_dump() for o in options],
                    **shown,
                    "why": why,
                },
                summary=narrate(self, "ask_user", f"Asking: {question}", question=question),
            )
        if self.mode == InteractionMode.auto and action not in self.researcher_decisions:
            self.assume(question, list(labels.values()), labels[recommended], why)
            return Answer(option_id=recommended, label=labels[recommended], text="", by="agent")
        if self._asker is None:
            raise RuntimeError("ask is only available while a run is being driven")
        default = OTHER_OPTION.id if sealed else recommended
        body, background = split_background(question)
        # the writer of the prompt reads the background and the agent's own reason; neither is
        # shown, both stay in the event and the stored question
        # words the agent wrote in the run's language go out as written: nothing rewrites them
        presenter = self._presenter
        if preserve_prompt:
            from .i18n import presenter_for  # noqa: PLC0415 - i18n imports the context types

            presenter = presenter_for(self.language)
        shown = (
            Shown(body, [*options, OTHER_OPTION], header)
            if as_written
            else await presenter.present(
                self, body, options, "\n".join(x for x in (background, why) if x), header
            )
        )
        more = self._engine_key not in NO_ASK_MORE
        reply = ""
        for round_ in range(ASK_MORE_ROUNDS + 1):
            prompt = self._prompt_of(shown.prompt, yours, reply, preserve_prompt=preserve_prompt)
            # the option that types an answer also takes a question: it says so
            offered = [self._typing(o) if more else o for o in shown.options]
            given = await self._asker(
                prompt,
                offered,
                default,
                shown.header,
                data,
                action,
            )
            if not (
                more
                and round_ < ASK_MORE_ROUNDS
                and given.option_id == OTHER_OPTION.id
                and given.actor == "user"
                and asks_more(given.text or "")
            ):
                break
            if self._ask_close is not None:
                self._ask_close()  # this answer is spent: the next ask opens its own gate
            reply = await self._answer_more(body, background, options, given.text or "")
        option_id = given.option_id or default
        labels[OTHER_OPTION.id] = OTHER_OPTION.label
        answer = Answer(
            option_id=option_id,
            label=labels.get(option_id, OTHER_OPTION.label),
            text=given.text or "",
            # an answer sent by the system (a reviewing agent) is not the researcher's
            by="researcher" if given.actor == "user" else "agent",
            params=dict(given.params),
            gate_id=self.last_gate_id,
            sets=next((o.sets for o in options if o.id == option_id), []),
        )
        if answer.by == "researcher" and answer.gate_id:
            self.gate_answers[answer.gate_id] = answer
        return answer

    def _typing(self, option: AskOption) -> AskOption:
        """The option that types an answer, worded as the one that also asks more."""
        if option.id != OTHER_OPTION.id:
            return option
        gate = self._presenter.gate
        return option.model_copy(
            update={"label": gate(TYPE_OR_ASK_LABEL), "description": gate(TYPE_OR_ASK_DOES)}
        )

    def _prompt_of(
        self, prompt: str, yours: bool, reply: str, *, preserve_prompt: bool = False
    ) -> str:
        """What the gate shows: the prompt within ``ASK_MAX_CHARS``, the mark of a decision that is
        the researcher's alone, and the answer to the question they just asked."""
        gate = self._presenter.gate
        tail = [gate(YOURS_TAG)] if yours else []
        if reply:
            tail.append(reply)
        room = ASK_MAX_CHARS - sum(len(x) + 2 for x in tail)
        head = (
            prompt
            if preserve_prompt
            else capped(without_repeated_why(prompt), room, gate(IN_REPORT))
        )
        return "\n\n".join([head, *tail])

    async def _answer_more(
        self, body: str, background: str, options: list[AskOption], typed: str
    ) -> str:
        """The lines that show the researcher's question and the agent's answer to it."""
        from .ask_more import answer  # noqa: PLC0415 - the call machinery imports this module

        gate = self._presenter.gate
        said = await answer(self, body, background, options, typed)
        asked = " ".join(typed.split())[:200]
        return f"{gate(ASKED_LABEL)}{asked}\n{gate(ANSWER_LABEL)}{said}"

    def _read_asked(self) -> list[dict[str, Any]]:
        try:
            data = json.loads((self._store.step_dir(self.step_key) / ASKED_FILE).read_bytes())
        except (OSError, ValueError):
            return []
        return data if isinstance(data, list) else []

    def researcher_said(self, limit: int = 6) -> list[dict[str, str]]:
        """The researcher's own answers at the gates of this step so far, newest last: the decision
        they were asked (its first line) and the words or option they gave."""
        found = []
        for entry in self._read_asked():
            answer = entry.get("answer") or {}
            if answer.get("by") != "researcher":
                continue
            asked = split_background(str(entry.get("question", "")))[0].split("\n")[0]
            found.append(
                {
                    "asked": asked[:160],
                    "answer": (answer.get("text") or answer.get("label") or "")[:200],
                }
            )
        return found[-limit:]

    def _write_asked(self, entries: list[dict[str, Any]]) -> None:
        write_atomic(self._store.step_dir(self.step_key) / ASKED_FILE, encode(entries))

    # -- agent logs and a step's saved state -------------------------------------------

    def agent_logs(self) -> DirectoryLogStore:
        """Where this step's agents keep their logs (``run_agent``): the step directory."""
        return DirectoryLogStore(self._store.step_dir(self.step_key))

    def claim_key(self, key: str) -> str:
        """The log key of the next agent or call named ``key`` in this step run: ``key``, then
        ``key~1``, ``key~2`` for repeats. A rerun of the step counts from the start again."""
        return claim(self._keys, self._keys_lock, key)

    def _agent_state_path(self, agent: str) -> Path:
        return self._store.agent_state_path(self.step_key, agent)

    @property
    def asks_used(self) -> int:
        """Asks made in this step. A resumed agent restores it, so a rerun matches each question
        with its stored answer and the ``MAX_ASKS`` limit holds across pauses."""
        return self._asked

    @asks_used.setter
    def asks_used(self, count: int) -> None:
        self._asked = count

    def save_agent_state(self, agent: str, state: dict[str, Any]) -> None:
        # Saved after every change of a step's state and read back only by ``load_step_state``:
        # compact JSON, which the C encoder writes; an indented dump runs the Python one, 2x slower.
        data = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        write_atomic(self._agent_state_path(agent), data.encode("utf-8"))

    def load_step_state(self, name: str) -> dict[str, Any] | None:
        """What a step saved (``save_agent_state``) before it asked: a rerun after a pause starts
        from it instead of calling the model again. A back edge's archive deletes it."""
        return self._store.load_step_state(self.step_key, name)

    def checkpoint(self) -> None:
        """Call between slow units of work: raises when the run is paused or cancelled."""
        self._control.check()
