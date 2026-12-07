"""The data agent's sandbox: the SDK's ``SandboxAgent`` on Docker with the network off.

The sandbox starts with ``features.csv``: the latest data version's readable table without the
outcome column, so code there cannot read the outcome. ``data_load_outcome`` (``reads_outcome``:
the runtime refuses it before the seal) adds ``exploration.csv``, the exploration rows with the
outcome, read through the core's ``SealGate``, which records one ``Look``.

Every shell call is a ``Run`` of the Study Record (``on_run``): its command, the tables the sandbox
held, the image, how it ended and its output after ``CellDisclosure``; the model gets the run's id
to cite as evidence. Without Docker or the image, the shell is a tool that answers
``sandbox_unavailable``, records the run so, and puts "không điều tra được bằng code" on the
quality card; code never runs outside the sandbox.

``app.state.workspace_sandbox`` (tests) replaces how the client is made: a callable returning
``(client, options)``, or None for no sandbox.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.sandbox import Manifest, SandboxRunConfig
from agents.sandbox.entries import File
from logos_agent import (
    ExecDisclosure,
    Refused,
    Result,
    Sandbox,
    ShellRun,
    ToolSpec,
    call_key,
    shell_guardrail,
    tool,
)
from logos_agent import shell as shell_capability
from logos_data.cleaning import CleaningError
from logos_data.objects import DatasetVersion, Run
from logos_data.params import Params
from logos_data.runs import add_run
from logos_data.seal import SealGate

from management.workspace import objects
from management.workspace.data import service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.store import Actor, WorkspaceRecord, object_id

IMAGE_ENV = "LOGOS_DATA_SANDBOX_IMAGE"
DEFAULT_IMAGE = "logos-data-sandbox:latest"
FEATURES = "features.csv"
EXPLORATION = "exploration.csv"
UNAVAILABLE = "sandbox_unavailable"
NO_CODE = "no_code_investigation"
NO_CODE_TEXT = "không điều tra được bằng code"
INSTRUCTIONS = (
    "Your evidence is code you write. Run python3 with pandas, scikit-learn, scipy, statsmodels, "
    "ruptures or cleanlab through exec_command, in /workspace. features.csv holds the table "
    "without the outcome; after the seal, data_load_outcome adds exploration.csv (the "
    "exploration rows with the outcome). The sandbox has no network. Your code must print one "
    "JSON object on its last line: cells ({'n': rows, 'mean': ...}) and summary statistics "
    "under their names, never rows or raw values; a field that breaks the disclosure policy "
    "(see exec_command) comes back as a placeholder with a reason_code and safe_alternative. "
    "Each call gives a run_id: cite it as evidence when you add or reject a finding."
)


def disclosure() -> ExecDisclosure:
    """What code may print: the rules of the guardrail, with the data core's ``min_cell``."""
    return ExecDisclosure(min_cell=Params().min_cell)


def image() -> str:
    return os.environ.get(IMAGE_ENV, DEFAULT_IMAGE)


def client_and_options(app_state) -> tuple[Any, Any] | None:
    """The SDK's Docker client with the network off, or None when Docker or the image is
    missing."""
    factory = getattr(app_state, "workspace_sandbox", None)
    if factory is not None:
        return factory()
    try:
        import docker
        from agents.sandbox.sandboxes.docker import (
            DockerSandboxClient,
            DockerSandboxClientOptions,
        )

        engine = docker.from_env()
        engine.images.get(image())
    except Exception:  # no docker package, no daemon or no image: no sandbox
        return None
    return DockerSandboxClient(engine), DockerSandboxClientOptions(
        image=image(), network_mode="none"
    )


def _csv(frame) -> bytes:
    buffer = io.BytesIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def features(record: WorkspaceRecord) -> dict[str, Any]:
    """The table the sandbox starts with, without the outcome; empty with no data version."""
    if not list(record.items(DatasetVersion)):
        return {"version": None, "files": {}, "columns": []}
    cleaning = service.cleaning(record)
    frame = cleaning.frame
    if cleaning.outcome is not None:
        frame = frame.drop(columns=[cleaning.outcome])
    files = {FEATURES: _csv(frame)}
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
        "runs": made,
        "files": files,
        "columns": [str(c) for c in cleaning.frame.columns],
        "outcome": cleaning.outcome,
    }


@dataclass
class DataSandbox:
    context: Any
    found: tuple[Any, Any] | None
    version: str | None
    files: dict[str, bytes]
    columns: list[str]
    outcome: str | None = None
    session: Any = field(default=None, repr=False)
    tables: dict[str, str] = field(default_factory=dict)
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

    def _actor(self) -> Actor:
        return Actor("agent", self.context.user_id, f"{self.context.role}:{self.context.model}")

    async def _work(self, work) -> Any:
        try:
            return await jobs_of(self.context.app_state).run(
                self.context.app_state, self.context.workspace_id, work, self._actor()
            )
        except KNOWN as error:
            raise Refused(str(error)) from error

    def _id(self, core: str) -> str:
        return object_id(core, self.context.workspace_id)

    async def on_run(self, run: ShellRun) -> str:
        """Record a run of the shell; its id, as the Workspace knows it."""
        made = await self._work(
            lambda r: add_run(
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
                reads_outcome=EXPLORATION in self.tables,
            )
        )
        return self._id(made.id)

    def bind(self, session: Any) -> None:
        self.session = session

    def sandbox(self) -> Sandbox:
        assert self.found is not None
        client, options = self.found
        policy = disclosure()
        guard = shell_guardrail(
            policy,
            self.on_run,
            lambda: self.columns,
            state=lambda: self.tables,  # the same call on other tables is another call
            known=self.known,
        )
        return Sandbox(
            run_config=SandboxRunConfig(client=client, options=options),
            capabilities=[
                shell_capability(
                    guard, self.bind, description=policy.policy(), needs_approval=self.budget
                )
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
            words=["loaded"],
            title="Nạp phần khám phá có outcome vào sandbox",
        )
        async def data_load_outcome() -> Result:
            """After the seal: add exploration.csv (the exploration rows, with the outcome) to
            the sandbox. Each call is one look at the outcome, recorded."""
            if self.session is None:
                raise Refused(UNAVAILABLE)

            def read(record: WorkspaceRecord) -> bytes:
                cleaning = service.cleaning(record)
                if cleaning.outcome is None:
                    raise CleaningError("no outcome is declared for this data version")
                gate = SealGate(cleaning.frame, cleaning.seal, record)
                return _csv(gate.exploration("agent_sandbox", [cleaning.outcome]))

            data = await self._work(read)
            await self.session.write(Path(EXPLORATION), io.BytesIO(data))
            self.tables[EXPLORATION] = _sha(data)
            return Result({"loaded": {"n": data.count(b"\n") - 1}})

        return data_load_outcome

    def _unavailable(self) -> ToolSpec:
        @tool(
            reads_outcome=False,
            changes_data=False,
            decision=False,
            words=["status", UNAVAILABLE, "reason", NO_CODE_TEXT],
            title="Chạy code (không có sandbox)",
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
                refs=[objects.ref("data.run", self._id(run.id), 1)],
            )

        return exec_command


async def data_sandbox(context) -> DataSandbox:
    """The sandbox of a data Workspace's turn, from its latest data version."""
    loaded = await jobs_of(context.app_state).run(
        context.app_state,
        context.workspace_id,
        features,
        Actor("agent", context.user_id, f"{context.role}:{context.model}"),
    )
    sandbox = DataSandbox(
        context=context,
        found=client_and_options(context.app_state),
        version=loaded["version"],
        files=loaded["files"],
        columns=loaded["columns"],
        outcome=loaded.get("outcome"),
    )
    # a run of this call on these tables is not made twice, in this turn or after an interrupted
    # one: the call hash finds it
    for run in loaded.get("runs") or []:
        key = call_key(json.dumps({"cmd": run.command}), sandbox.tables)
        sandbox.known[key] = {
            "run_id": sandbox._id(run.id),
            "execution_status": run.execution_status,
            "output_status": run.output_status,
            **({"output": run.output} if run.output is not None else {}),
        }
    return sandbox
