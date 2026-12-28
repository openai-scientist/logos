"""The data agent's sandbox: the SDK's ``SandboxAgent`` on Docker with the network off.

The sandbox starts with ``features.parquet``: the latest data version's readable table without the
outcome column, so code there cannot read the outcome; and, once the recipe has approved steps,
``clean.parquet``: the same table after them (layer 2), so a check of the treatment reads what
it made. The critic's blind analysis gets no ``clean.parquet``: it is the assistant's work.
``data_load_outcome`` adds ``exploration.csv``: after the seal the exploration rows with the
outcome, before it every row (a later seal is then late), read through the core's ``SealGate``,
which records one ``Look``, and, once steps are approved, ``clean_exploration.csv``, the same rows
after them.

Every shell call is a ``Run`` of the Study Record (``on_run``): its command, the tables the sandbox
held, the image, how it ended and its output after ``CellDisclosure`` (a cell of fewer than
``Params.min_cell`` rows keeps only its count); the model gets the run's id to cite as evidence. A
run while ``exploration.csv`` is in the sandbox reads the outcome: it is one more ``Look``, through
the same gate, based on the run, so the record counts every read, not only the load. Without
Docker or the image, the shell is a tool that answers ``sandbox_unavailable``, records the run so,
and puts "cannot be investigated with code" on the quality card; code never runs outside the
sandbox.

A column declared an outcome, or another seal, discards the container (``DataSandbox.current``):
the turn goes on in a fresh one, so no copy of the table that code saved is read after it.

While no outcome is declared the table holds every column. One declared later makes each run before
it a look at every row of it (``Cleaning.declare_outcome``), so its claims are exploratory.

``app.state.workspace_sandbox`` (tests) replaces how the client is made: a callable returning
``(client, options)``, or None for no sandbox.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import pandas as pd
from agents.sandbox import Manifest, SandboxRunConfig
from agents.sandbox.entries import File
from logos_agent import (
    Refused,
    Result,
    Sandbox,
    ShellRun,
    ToolSpec,
    call_key,
    renew,
    shell_guardrail,
    tool,
)
from logos_agent import shell as shell_capability
from logos_data.objects import DatasetVersion, Run
from logos_data.params import params_of
from logos_dataset.cleaning import CleaningError
from logos_dataset.facts import FACTS
from logos_dataset.rebuild import recipe_sha256, table_bytes
from logos_dataset.runs import add_run
from logos_dataset.seal import SealGate
from logos_dataset.steps import UNAVAILABLE, apply_recipe

from management.workspace import objects
from management.workspace.data import service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.store import WorkspaceRecord
from management.workspace.exposure import OPEN
from management.workspace.record import Actor, object_id
from management.workspace.sandbox import client_and_options, disclosure, image

logger = logging.getLogger(__name__)
CRITIC = "critic"  # the role of the independent review (``logos_agent.Role.CRITIC``)
FEATURES = "features.parquet"
CLEAN = "clean.parquet"
#: a command that holds its own code and needs no file an earlier command wrote
SELF_CONTAINED = re.compile(r"\s*python3?\s+(-c\b|-\s*<<)")
EXPLORATION = "exploration.csv"
#: The same rows after the approved cleaning steps, loaded with it once there are any.
CLEAN_EXPLORATION = "clean_exploration.csv"
NO_CODE = "no_code_investigation"
NO_CODE_TEXT = "cannot be investigated with code"
#: The tables in each session's container, what the runs in it can read; what the container was
#: opened under (``standing``), and how many the session had before it.
HELD: WeakKeyDictionary[Any, tuple[dict[str, str], dict[str, Any]]] = WeakKeyDictionary()
#: Told with a declared outcome and with a seal.
STARTS_AGAIN = (
    "starts again with the tables as they may be read now: the files your code wrote there and "
    "exploration.csv are gone, so run again what you need"
)
#: The check of the look a run that read the outcome is.
RUN_LOOK = "agent_run"
_FILES = (
    "Your evidence is code you write. Run python3 with pandas, scikit-learn, scipy, "
    "statsmodels, ruptures or cleanlab through exec_command, in /workspace. features.parquet "
    "holds the table without the outcome; clean.parquet, when present, the same table after the "
    "approved steps (the flags they add included). While no outcome is declared, features.parquet "
    "holds every column, and a run then counts as a look at whichever column is declared the "
    "outcome later: declare it, or that there is none, as soon as a source or the researcher says "
    "so. data_load_outcome adds exploration.csv with the outcome (after the seal the exploration "
    "rows; before it every row, and a later seal is then late, so what rests on it stays "
    "exploratory) and, once steps are approved, clean_exploration.csv, the same rows cleaned: "
    "analyse that one. A declared outcome and a new seal each start the sandbox again: your own "
    "files and exploration.csv are gone. Every run while exploration.csv is there counts as having "
    "read the outcome, whatever file it opens, and is then no evidence for cleaning or for the "
    "reading of a finding: run those first. The sandbox has no network. "
)
_CITE = "Each call gives a run_id: cite it as evidence for what it shows."
INSTRUCTIONS = _FILES + (
    "Your code must print one JSON object on its last line: cells ({'n': rows, 'mean': ...}) and "
    "summary statistics under their names, never rows or raw values; a field that breaks the "
    "disclosure policy (see exec_command) comes back as a placeholder with a reason_code and "
    "safe_alternative. "
) + _CITE  # fmt: skip
#: The same, in a Workspace whose data the model may see (``exposure.OPEN``).
OPEN_INSTRUCTIONS = _FILES + (
    "You may see this Workspace's data: print what you need (rows, values, distinct levels, "
    "errors) and read it; every run is recorded with what it showed. "
) + _CITE  # fmt: skip


def _csv(frame) -> bytes:
    buffer = io.BytesIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


def clean_rows(cleaning, version, rows) -> bytes:
    """The exploration rows ``rows`` (read through the seal's gate) as ``version``'s steps leave
    them, with the outcome."""
    table = cleaning.tier2(version)
    return _csv(table.loc[table.index.isin(rows.index)])


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def levels(frame, min_cell: int) -> list[str]:
    """The text levels of the table's columns that at least ``min_cell`` rows hold: a code to
    clean (``unknown``, ``Male `` beside ``male``) the agent may name, as it names a column. A
    rarer level may be one row's own value and stays withheld."""
    out: set[str] = set()
    for name in frame.columns:
        cells = frame[name]
        if pd.api.types.is_numeric_dtype(cells) or pd.api.types.is_datetime64_any_dtype(cells):
            continue
        tally = cells.dropna().map(str).value_counts()
        out.update(str(v) for v, n in tally.items() if n >= min_cell)
    return sorted(out)


def _features(frame: pd.DataFrame, protected: list[str], min_cell: int) -> tuple[bytes, list[str]]:
    """The table without any column declared an outcome as parquet, and its levels a result may
    name: written once per layer 1 and set of outcomes (``FACTS``)."""
    frame = frame.drop(columns=protected)
    return table_bytes(frame), levels(frame, min_cell)


def _clean(cleaning) -> tuple[bytes, list[str]] | None:
    """The table after the approved steps of the recipe, without any column declared an outcome,
    and its columns and levels a result may name; None with no step, or when the recipe cannot be
    applied here (a step written as code runs only in its own sandbox)."""
    recipe = cleaning.recipe()
    if not recipe:
        return None
    protected = list(cleaning.protected)

    def made() -> tuple[bytes, list[str]] | None:
        try:
            frame = apply_recipe(cleaning.frame, recipe, protected)
        except Exception as exc:  # noqa: BLE001 - no clean table, the sandbox still starts
            logger.info("no clean table for the sandbox: %s", type(exc).__name__)
            return None
        frame = frame.drop(columns=[c for c in protected if c in frame.columns])
        return table_bytes(frame), [
            *(str(c) for c in frame.columns),
            *levels(frame, cleaning.p.min_cell),
        ]

    key = (cleaning.version.tier1_sha256, recipe_sha256(recipe), tuple(sorted(protected)))
    return FACTS.of("sandbox_clean", (*key, cleaning.p.min_cell), made)


def standing(record: WorkspaceRecord) -> dict[str, Any]:
    """What decides which cells of the outcome a container may hold: the data version, the columns
    declared an outcome and the seal. A container opened under another is not used again."""
    if not list(record.items(DatasetVersion)):
        return {"version": None, "protected": [], "seal": None}
    cleaning = service.cleaning(record)
    return {
        "version": cleaning.version.id,
        "protected": sorted(cleaning.protected),
        "seal": None if cleaning.seal is None else cleaning.seal.id,
    }


def features(record: WorkspaceRecord, clean: bool = True) -> dict[str, Any]:
    """The tables the sandbox starts with, without any column declared an outcome; empty with no
    data version. ``clean``: with the table after the recipe's approved steps too, when it has
    any. The words a result may hold: the column names and the levels at least
    ``Params.min_cell`` rows hold."""
    if not list(record.items(DatasetVersion)):
        return {
            "version": None,
            "under": standing(record),
            "files": {},
            "columns": [],
            "min_cell": params_of(record).min_cell,
        }
    cleaning = service.cleaning(record)
    table, words = FACTS.of(
        "sandbox_features",
        (cleaning.version.tier1_sha256, tuple(sorted(cleaning.protected)), cleaning.p.min_cell),
        lambda: _features(cleaning.frame, list(cleaning.protected), cleaning.p.min_cell),
    )
    files = {FEATURES: table}
    after = _clean(cleaning) if clean else None
    if after is not None:
        files[CLEAN], more = after
        words = sorted({*words, *more})
    tables = {name: _sha(data) for name, data in files.items()}
    made = [
        run
        for run in record.items(Run)
        if run.execution_status == "succeeded"
        and run.tables == tables
        and cleaning.version.id in run.based_on
    ]
    return {
        "version": cleaning.version.id,
        "under": standing(record),
        "runs": made,
        "files": files,
        "columns": [*(str(c) for c in cleaning.frame.columns), *words],
        "min_cell": cleaning.p.min_cell,
    }


@dataclass
class DataSandbox:
    context: Any
    found: tuple[Any, Any] | None
    version: str | None
    files: dict[str, bytes]
    columns: list[str]
    min_cell: int
    #: whether the tables after the recipe may enter: not in the critic's blind analysis, as they
    #: are the assistant's work
    clean: bool = True
    session: Any = field(default=None, repr=False)
    tables: dict[str, str] = field(default_factory=dict)
    #: what the container was opened under (``standing``), and the containers before it
    opened: dict[str, Any] = field(default_factory=lambda: {"under": None, "containers": 0})
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    # runs already made on these tables, by the hash of their call: a call that comes again, in
    # this turn or after an interrupted one, gets the run it made, and the sandbox does not run
    known: dict[str, dict[str, Any]] = field(default_factory=dict)
    # the runtime's budget check, for the SDK's own tool (set where the runtime is built)
    budget: Any = False

    def __post_init__(self) -> None:
        self.tables = {name: _sha(data) for name, data in self.files.items()}

    @property
    def available(self) -> bool:
        return self.found is not None

    @property
    def state(self) -> list[Any]:
        return [self.tables, self.opened["containers"]]

    def _actor(self) -> Actor:
        return Actor("agent", self.context.user_id, f"{self.context.role}:{self.context.model}")

    async def _work(self, work) -> Any:
        try:
            return await jobs_of(self.context.app_state).run(
                self.context.app_state, self.context.workspace_id, work, self._actor()
            )
        except KNOWN as error:
            raise Refused(str(error)) from error

    def _object_id(self, core: str) -> str:
        return object_id(core, self.context.workspace_id)

    @property
    def unsealed(self) -> bool:
        """Whether a look at the outcome may come before the seal. The researcher's agent may
        (the look is recorded and a later seal is late); the critic may not: it reviews the work
        independently, and its look would make the researcher's seal late."""
        return getattr(self.context, "role", None) != CRITIC

    async def on_run(self, run: ShellRun) -> str:
        """Record a run of the shell, and the look at the outcome it is when it read one; its id,
        as the Workspace knows it."""

        def record(r: WorkspaceRecord) -> Any:
            # a column declared an outcome while the code ran was in the table it read
            before = (self.opened["under"] or {}).get("protected")
            reads = EXPLORATION in self.tables or (
                before is not None and before != standing(r)["protected"]
            )
            made = add_run(
                r,
                command=run.command,
                image=image(),
                execution_status=run.execution_status,  # type: ignore[arg-type]
                output_status=run.output_status,  # type: ignore[arg-type]
                reason_code=run.reason_code,
                version_id=self.version,
                tables=dict(self.tables),
                exit_code=run.exit_code,
                output=run.output,
                reads_outcome=reads,
                call_id=run.call_id,
            )
            if reads:
                cleaning = service.cleaning(r)
                gate = SealGate(cleaning.frame, cleaning.seal, r, allow_unsealed=self.unsealed)
                gate.exploration(RUN_LOOK, cleaning.protected, based_on=[made.id])
            return made

        made = await self._work(record)
        return self._object_id(made.id)

    def bind(self, session: Any) -> None:
        """A turn that goes on after the researcher's answer comes back to the same container:
        the tables it holds are those put there before, the outcome's included."""
        self.session = session
        self.tables, self.opened = HELD.setdefault(session, (self.tables, self.opened))

    @asynccontextmanager
    async def current(self):
        """The container as the record allows it now, held so while it is used. Once a column is
        declared an outcome or another seal made, the old one is discarded with every file code
        wrote there, a copy of the table among them, and a fresh one holds the record's tables."""
        async with self.lock:
            under = await self._work(standing)
            if under != self.opened["under"]:
                now = await self._work(lambda record: features(record, self.clean))
                await renew(self.found, self.session, now["files"])
                self.tables.clear()
                self.tables.update({name: _sha(data) for name, data in now["files"].items()})
                self.opened.update(under=now["under"], containers=self.opened["containers"] + 1)
                self.version, self.columns = now["version"], now["columns"]
            yield

    def sandbox(self) -> Sandbox:
        assert self.found is not None
        client, options = self.found
        policy = disclosure(self.min_cell, open_=getattr(self.context, "scope", None) == OPEN)
        guard = shell_guardrail(
            policy,
            self.on_run,
            lambda: self.columns,
            # the same call on other tables or in another container is another call
            state=lambda: self.state,
            known=self.known,
        )
        return Sandbox(
            run_config=SandboxRunConfig(client=client, options=options),
            capabilities=[
                shell_capability(
                    guard,
                    self.bind,
                    description=policy.policy(),
                    needs_approval=self.budget,
                    around=self.current,
                )  # fmt: skip
            ],
            manifest=Manifest(entries={n: File(content=d) for n, d in self.files.items()}),
        )

    def tools(self) -> list[ToolSpec]:
        return [self._load_outcome()] if self.available else [self._unavailable()]

    def _load_outcome(self) -> ToolSpec:
        @tool(
            reads_outcome=True,
            changes_data=False,
            decision=False,
            words=["loaded", "clean", "sealed_not_missing"],
            title="Load the outcome into the sandbox",
        )
        async def data_load_outcome() -> Result:
            """Put the outcome in the sandbox (see the sandbox's files); call again after a new
            step. Each call is one recorded look. ``sealed_not_missing`` counts the rows sealed for
            the confirmation: they have an outcome not shown yet, so they are never missing data
            nor a selected subset."""
            if self.session is None:
                raise Refused(UNAVAILABLE)

            def read(record: WorkspaceRecord) -> tuple[bytes, bytes | None, int, int]:
                cleaning = service.cleaning(record)
                if cleaning.outcome is None:
                    raise CleaningError("no outcome is declared for this data version")
                gate = SealGate(cleaning.frame, cleaning.seal, record, allow_unsealed=self.unsealed)
                rows = gate.exploration("agent_sandbox", cleaning.protected)
                clean = (
                    clean_rows(cleaning, cleaning.head(), rows)
                    if self.clean and cleaning.recipe() else None
                )  # fmt: skip
                return _csv(rows), clean, len(rows), len(cleaning.frame) - len(rows)

            async with self.current():
                data, clean, count, aside = await self._work(read)
                await self.session.write(Path(EXPLORATION), io.BytesIO(data))
                self.tables[EXPLORATION] = _sha(data)
                if clean is not None:
                    await self.session.write(Path(CLEAN_EXPLORATION), io.BytesIO(clean))
                    self.tables[CLEAN_EXPLORATION] = _sha(clean)
            loaded = {"loaded": {"n": count}}
            if aside:
                loaded["sealed_not_missing"] = {"n": aside}
            if clean is not None:
                loaded["clean"] = {"n": len(pd.read_csv(io.BytesIO(clean), usecols=[0]))}
            return Result(loaded)

        return data_load_outcome

    def _unavailable(self) -> ToolSpec:
        @tool(
            reads_outcome=False,
            changes_data=False,
            decision=False,
            words=["status", UNAVAILABLE, "reason", NO_CODE_TEXT],
            title="Run code (no sandbox)",
            name="exec_command",
        )
        async def exec_command(cmd: str) -> Result:
            """Run a shell command in the sandbox."""

            def note(record: WorkspaceRecord) -> Any:
                run = add_run(
                    record,
                    command=cmd,
                    image=image(),
                    execution_status="failed",
                    output_status="withheld",
                    reason_code=UNAVAILABLE,
                    version_id=self.version,
                )
                if self.version is not None:
                    service.cleaning(record).add_limitation(NO_CODE, NO_CODE_TEXT)
                return run

            run = await self._work(note)
            return Result(
                {"status": UNAVAILABLE, "reason": NO_CODE_TEXT},
                refs=[objects.ref("data.run", self._object_id(run.id), 1)],
            )

        return exec_command


async def data_sandbox(context, clean: bool = True) -> DataSandbox:
    """The sandbox of a data Workspace's turn, from its latest data version; ``clean``: with the
    table after the recipe (``features``)."""
    loaded = await jobs_of(context.app_state).run(
        context.app_state,
        context.workspace_id,
        lambda record: features(record, clean),
        Actor("agent", context.user_id, f"{context.role}:{context.model}"),
    )
    sandbox = DataSandbox(
        context=context,
        found=client_and_options(context.app_state),
        version=loaded["version"],
        files=loaded["files"],
        columns=loaded["columns"],
        min_cell=loaded["min_cell"],
        clean=clean,
        opened={"under": loaded["under"], "containers": 0},
    )
    # a run of this call on these tables is not made twice, in this turn or after an interrupted
    # one: the call hash finds it
    for run in loaded.get("runs") or []:
        if not SELF_CONTAINED.match(run.command):
            continue  # the files of an earlier turn's container are gone: it runs again
        key = call_key(json.dumps({"cmd": run.command}), sandbox.state)
        sandbox.known[key] = {
            "run_id": sandbox._object_id(run.id),
            "execution_status": run.execution_status,
            "output_status": run.output_status,
            **({"output": run.output} if run.output is not None else {}),
        }
    return sandbox
