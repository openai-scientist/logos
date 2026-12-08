"""What an engine declares: steps, edges, gates and schemas. Validated once, at construction."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from logos_contract import (
    EVIDENCE_RECORDS,
    PLATFORM_EXPERIMENT_RESULT,
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
    STAGE_STORY,
    GateAnswer,
    GateKind,
    GateOption,
    GateSelection,
    InteractionMode,
    Phase,
    ResearchProfile,
    parse_schema_id,
)
from pydantic import BaseModel, Field, ValidationError, create_model

if TYPE_CHECKING:
    from .context import RunContext
    from .store import RunStore

OutputValue = bytes | str | dict[str, Any] | list[Any]
KEY = re.compile(r"^[a-z][a-z0-9_]*$")
OUTPUT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Auto never opens a mid-stage gate. Light declares at most three; a stage keeps to two the
# gates one run can open (a gate's `when` decides whether it opens).
GATE_MODES = frozenset({InteractionMode.light})
MAX_LIGHT_GATES = 3
# Schemas the contract owns and the Platform reads; any engine may output them.
CONTRACT_OUTPUT_SCHEMAS = frozenset(
    {
        EVIDENCE_RECORDS,
        PLATFORM_EXPERIMENT_RESULT,
        REVIEW_FINDINGS,
        REVISION_DIFF,
        REVISION_RESPONSE,
        STAGE_STORY,
    }
)


#: The settings fields that hold the smallest number of rows a released value may rest on.
MIN_CELL_FIELDS = ("min_cell", "exploration_min_cell")


class SpecError(ValueError):
    """The engine declaration is inconsistent."""


class EngineBaseSettings(BaseModel):
    """Settings every engine has; the engine's own settings model is merged with it."""

    #: The most tokens (input + output) one stage run may use; 0, the default, sets no stage cap
    #: and leaves the run's budget, which the researcher sets, as the only ceiling. A cap ends the
    #: stage with what it has when it is spent, even while its work still adds value: set one only
    #: to guard against a stage that loops. Tokens the provider served from its cache are not
    #: counted either way.
    stage_max_tokens: int = Field(0, ge=0)
    #: The most questions the agent of one step may choose to ask the researcher. A permission the
    #: researcher's own settings require is not counted.
    ask_limit: int = Field(3, ge=1)


@dataclass
class StepResult:
    """What a step returns. ``next`` must be listed in ``edges[step.key]``; None means the
    following step. ``review_complete`` is None when the step has no opinion."""

    outputs: dict[str, OutputValue] = field(default_factory=dict)
    next: str | None = None
    review_complete: bool | None = None
    gaps: list[str] = field(default_factory=list)


StepFn = Callable[["RunContext"], "StepResult | Awaitable[StepResult]"]


@dataclass(frozen=True)
class Step:
    """``run`` may be sync (runs in a thread) or async. ``retryable`` allows one retry after an
    exception."""

    key: str
    label: str
    phase: Phase
    run: StepFn
    retryable: bool = False


# question: (prompt, options) with the first option as the default.
# artifact_review: (prompt, output names to upload as drafts).
GatePayload = tuple[str, "list[GateOption] | list[str]"]


@dataclass(frozen=True)
class GateSpec:
    """``apply`` returns None (continue) or a step key from ``edges[after_step]``."""

    key: str
    kind: GateKind
    after_step: str
    modes: frozenset[InteractionMode]
    payload: Callable[[RunContext], GatePayload]
    apply: Callable[[RunContext, GateAnswer], str | None | Awaitable[str | None]]
    # What the researcher may pick here (the ids the Platform accepts); None when nothing.
    selection: Callable[[RunContext], GateSelection | None] | None = None
    # The gate opens only when this returns True; None means always.
    when: Callable[[RunContext], bool] | None = None
    # A short topic label (at most 12 characters) shown above a question gate.
    header: str = ""
    # What the gate decides, as a stable name (``Gate.action``); empty when it has none.
    action: str = ""


@dataclass
class EngineSpec:
    engine_key: str
    version: str
    steps: Sequence[Step]
    primary_artifact: str
    # output file name -> schema id. Every published or draft artifact is declared here.
    output_schemas: Mapping[str, str]
    edges: Mapping[str, Sequence[str]] = field(default_factory=dict)
    # (from_step, to_step) of every back edge -> the most passes through it.
    max_loops: Mapping[tuple[str, str], int] = field(default_factory=dict)
    gates: Sequence[GateSpec] = ()
    input_schemas: Sequence[str] = ()
    # The inputs without which a run cannot start; the Platform checks them at accept.
    required_input_schemas: Sequence[str] = ()
    # The inputs read from the stage before this one, when there is one; the Platform checks them
    # when it accepts that stage.
    reads_from_previous: Sequence[str] = ()
    profiles: Sequence[ResearchProfile] = (ResearchProfile(),)
    integrations: Sequence[str] = ()
    optional_integrations: Sequence[str] = ()
    activity_types: Sequence[str] = ()
    feedback_schemas: Sequence[str] = ()
    auto_revision: bool = False
    # A model rewrites each question into the run's language before the gate shows it. Off: the
    # stage writes its gates in that language itself. The writing engine is on whatever this says.
    rewrites_gates: bool = False
    # Upload each declared output but the primary as soon as the step that wrote it is done, and
    # again when a rerun changes it; False uploads them once, when the run publishes.
    deliver_each_step: bool = False
    reuses_prior_run: bool = False
    # Engine state outside the steps, copied after the engine copied the finished steps of the
    # prior run: (prior run dir, new run dir, prior run id, new run id). None means none.
    reuse_prior: Callable[[Path, Path, str, str], None] | None = None
    # Recover this engine's durable state of the first unfinished step of a compatible rerun.
    recover_checkpoint: Callable[[RunStore, RunStore, str], bool] | None = None
    # The step a revision run (``inputs.revision``) restarts at: the steps before it are reused from
    # the prior run, although the feedback differs. None: a revision gets no special reuse.
    revise_entry: str | None = None
    # Admin-tunable settings of the engine, every field with a default. None means none of its own.
    settings_model: type[BaseModel] | None = None
    # Stage actions that require a researcher answer even in auto mode.
    researcher_decisions: frozenset[str] = frozenset()
    # Called when the stage completes: the ids the Platform accepts at accept time, from the
    # published outputs. It replaces the selection of the gates. None means no final selection.
    final_selection: Callable[[RunContext], GateSelection | None] | None = None
    # Called for a step the runner skips because its outputs are still valid (a resumed run, or
    # steps reused from a prior run), with the step key: the engine sends that step's content
    # events again (``RunContext.content`` drops what this run already sent). None: no replay.
    replay: Callable[[RunContext, str], Awaitable[None]] | None = None
    # Where a run ends early, by its settings: the step after which it publishes and the output
    # that is then its primary artifact. None (or a hook that returns None) runs every step and
    # publishes ``primary_artifact``.
    early_end: Callable[[RunContext], tuple[str, str] | None] | None = None
    # Reads over a run's files that the Platform may call while the run lives or after it ended:
    # name -> (the run's context, the request body) -> a JSON answer. A tool never writes to the
    # run. None of them by default; an engine without a tool answers 404.
    tools: Mapping[str, Callable[[RunContext, dict[str, Any]], dict[str, Any]]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        self.steps = tuple(self.steps)
        self.gates = tuple(self.gates)
        if not KEY.match(self.engine_key):
            raise SpecError(f"engine_key {self.engine_key!r} must be snake_case")
        keys = [s.key for s in self.steps]
        if not keys or len(set(keys)) != len(keys) or not all(KEY.match(k) for k in keys):
            raise SpecError("steps need unique snake_case keys")
        if self.revise_entry is not None and self.revise_entry not in keys:
            raise SpecError(f"revise_entry {self.revise_entry!r} is not a step key")
        self._check_edges(keys)
        self._check_gates(keys)
        self._check_schemas()
        self._build_settings()

    def _build_settings(self) -> None:
        own = self.settings_model
        if own is None:
            self.settings_cls: type[EngineBaseSettings] = EngineBaseSettings
            return
        self.settings_cls = create_model(  # type: ignore[assignment]
            f"{own.__name__}WithBase", __base__=(own, EngineBaseSettings)
        )
        try:
            self.settings_cls()
        except ValidationError:
            raise SpecError("every field of settings_model needs a default") from None

    def _check_edges(self, keys: list[str]) -> None:
        order = {k: i for i, k in enumerate(keys)}
        back: set[tuple[str, str]] = set()
        for source, targets in self.edges.items():
            if source not in order:
                raise SpecError(f"edge from unknown step {source!r}")
            for target in targets:
                if target not in order:
                    raise SpecError(f"edge {source!r} -> unknown step {target!r}")
                if order[target] <= order[source]:
                    back.add((source, target))
        if set(self.max_loops) != back:
            raise SpecError(f"max_loops must list exactly the back edges {sorted(back)}")
        if any(n < 0 for n in self.max_loops.values()):
            raise SpecError("max_loops must not be negative")

    def _check_gates(self, keys: list[str]) -> None:
        gate_keys = [g.key for g in self.gates]
        if len(set(gate_keys)) != len(gate_keys) or not all(KEY.match(k) for k in gate_keys):
            raise SpecError("gates need unique snake_case keys")
        step_gate_clash = set(gate_keys) & set(keys)
        if step_gate_clash:
            raise SpecError(f"gate keys collide with step keys: {sorted(step_gate_clash)}")
        for gate in self.gates:
            if gate.after_step not in keys:
                raise SpecError(f"gate {gate.key!r} follows unknown step {gate.after_step!r}")
            if not gate.modes or not gate.modes <= GATE_MODES:
                raise SpecError(f"gate {gate.key!r} modes must be a subset of light")
        if sum(InteractionMode.light in g.modes for g in self.gates) > MAX_LIGHT_GATES:
            raise SpecError(f"light allows at most {MAX_LIGHT_GATES} gates")

    def _check_schemas(self) -> None:
        for name, schema in self.output_schemas.items():
            if not OUTPUT_NAME.match(name) or ".." in name:
                raise SpecError(f"output name {name!r} is not a safe file name")
            if not self.allows_schema(schema):
                raise SpecError(
                    f"schema {schema!r} must start with {self.engine_key!r}. "
                    "or be a contract schema"
                )
        if self.primary_artifact not in self.output_schemas:
            raise SpecError("primary_artifact must be declared in output_schemas")
        for schema in [*self.input_schemas, *self.feedback_schemas]:
            parse_schema_id(schema)
        if missing := sorted(set(self.required_input_schemas) - set(self.input_schemas)):
            raise SpecError(f"required inputs must be input_schemas: {', '.join(missing)}")
        if missing := sorted(set(self.reads_from_previous) - set(self.input_schemas)):
            raise SpecError(
                f"inputs read from the previous stage must be input_schemas: {', '.join(missing)}"
            )
        for activity in self.activity_types:
            if not activity.startswith(self.engine_key + "."):
                raise SpecError("activity_types must use the engine_key prefix")

    def allows_schema(self, schema_id: str) -> bool:
        """True for ``<engine_key>.*`` ids and the contract-owned output schemas."""
        parse_schema_id(schema_id)
        return schema_id.startswith(self.engine_key + ".") or schema_id in CONTRACT_OUTPUT_SCHEMAS

    def parse_settings(
        self, values: Mapping[str, Any], min_cell: int | None = None
    ) -> EngineBaseSettings:
        """The typed settings of a run. Raises ValueError for an unknown key or a bad value. The
        run's ``min_cell`` replaces the value of every field a stage keeps for it, so no stage
        applies another floor than the request's."""
        unknown = sorted(set(values) - set(self.settings_cls.model_fields))
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(unknown)}")
        held = dict(values)
        if min_cell is not None:
            held.update(
                {k: min_cell for k in MIN_CELL_FIELDS if k in self.settings_cls.model_fields}
            )
        try:
            return self.settings_cls.model_validate(held)
        except ValidationError as exc:
            fields = ", ".join(".".join(str(p) for p in e["loc"]) for e in exc.errors())
            raise ValueError(f"invalid settings: {fields}") from None

    # -- lookups ------------------------------------------------------------------------

    @property
    def stage_keys(self) -> list[str]:
        return [self.engine_key]

    def index(self, step_key: str) -> int:
        for i, step in enumerate(self.steps):
            if step.key == step_key:
                return i
        raise KeyError(step_key)

    def step(self, step_key: str) -> Step:
        return self.steps[self.index(step_key)]

    def gates_after(self, step_key: str) -> list[GateSpec]:
        return [g for g in self.gates if g.after_step == step_key]

    def gate(self, gate_key: str) -> GateSpec | None:
        return next((g for g in self.gates if g.key == gate_key), None)
