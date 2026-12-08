"""Helpers that tests of several files share."""

import hashlib
import itertools
import json
import pickle
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET, JobRequest, JobResult
from logos_contract.actions import PermissionPolicy, Preset
from logos_contract.artifacts import DataSource
from logos_contract.jobs import IngestReport, ProfileResult
from logos_contract.runs import ArtifactRef, InteractionMode
from logos_engine import InputFile
from logos_engine.answering import under_answer
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.harness.actions import _answered_by
from logos_engine.store import encode
from logos_engine.testing.gate import answered
from logos_tables import ops
from logos_tables.firewall import anchored, answer_gated
from logos_tables.masks import as_missing
from logos_tables.profiling import profile as profile_columns
from logos_tables.reading import read_dataset
from logos_tables.recipe import kept_words
from logos_tables.split import make_split

from logos_dataset import derived, screen, tables
from logos_dataset.documents import DOCUMENTS
from logos_dataset.prelude import PRELUDE
from logos_dataset.settings import DatasetSettings
from logos_dataset.workspace import columns_of, dictionary_of, put
from tests.fakes import case_params
from tests.fixtures import pair


def published(h, schema_id: str) -> bytes:
    """The last upload of this schema: a gate uploads its drafts earlier."""
    return [c for m, c in h.platform.artifacts.values() if m.schema_id == schema_id][-1]


def source_frame():
    return DataSource(filename="t.csv", format="csv", sha256="0" * 64)


_runs = itertools.count(1)
RUNNER = "0-test"


def runner_jobs(path: Path) -> Callable[[JobRequest], JobResult]:
    """A runner on the researcher's machine that holds the file at ``path``: it answers ``profile``
    and ``table`` jobs with the code the real runner runs, its gate included, minus its firewall and
    disclosure."""

    def answer(request: JobRequest) -> JobResult:
        if request.snapshot_sha256 != hashlib.sha256(path.read_bytes()).hexdigest():
            return JobResult(status="snapshot_changed", runner_version=RUNNER)
        if request.kind == "table":
            ask = request.table
            assert ask is not None
            loaded = read_dataset(path, ask.filename, ask.max_unpacked_bytes)
            kept = kept_words(ask.recipe.steps) if ask.recipe is not None else None
            frame = as_missing(ops.stored(loaded.frame), kept)
            answers = answer_gated(frame, anchored(ask, request.snapshot_sha256))
            return JobResult(status="done", table=answers, runner_version=RUNNER)
        assert request.kind == "profile" and request.profile is not None
        options = request.profile.options
        loaded = read_dataset(path, request.profile.filename, options.max_unpacked_bytes)
        found = ProfileResult(
            report=IngestReport.model_validate(loaded.to_report()),
            variables=profile_columns(loaded.frame, loaded, options),
            n_rows=len(loaded.frame),
            split=make_split(loaded.source.sha256, len(loaded.frame), options),
            disclosure=request.disclosure,
        )
        return JobResult(status="done", profile=found, runner_version=RUNNER)

    return answer


class StubCtx:
    """What the prelude, the tools and the checks use of a run context, kept in memory."""

    engine_key = "dataset"
    language = "en"

    def __init__(self, settings: DatasetSettings, params: dict[str, Any], inputs: list[InputFile]):
        self.run_id = f"stub-run-{next(_runs)}"
        self.settings = settings
        self.params = params
        self.inputs = inputs
        self.files: dict[str, bytes] = {}
        self.jobs: Callable[[JobRequest], JobResult] | None = None
        self.sent: list[JobRequest] = []
        self.uploads: dict[str, Any] = {}
        self.assumed: list[str] = []
        self.emitted: list[tuple[str, dict[str, Any], str | None]] = []
        self.emit_checks: list[bool] = []
        self.request = SimpleNamespace(  # a policy reads only these three fields
            permission_policy=PermissionPolicy(presets={"dataset": Preset.co_work}),
            interaction_mode=InteractionMode.light,
            stage_key="dataset",
        )

    def upload_blocking(self, name: str, schema_id: str, body: Any) -> None:
        self.uploads[name] = body

    def run_job_blocking(
        self, request: JobRequest, *, timeout_seconds: float, fresh: bool = False
    ) -> JobResult:
        assert self.jobs is not None, "this run has no runner"
        self.sent.append(request)
        return self.jobs(request)

    def input(self, schema_id: str) -> InputFile | None:
        return next((i for i in self.inputs if i.ref.schema_id == schema_id), None)

    def write(self, name: str, value: Any) -> None:
        self.files[name] = encode(value)

    def read_bytes(self, step_key: str, name: str) -> bytes:
        return self.files[name]

    def checkpoint(self) -> None:
        return None

    def emit(
        self,
        activity_type: str,
        payload: dict[str, Any],
        summary: str | None = None,
        *,
        check: bool = True,
    ) -> None:
        self.emitted.append((activity_type, payload, summary))
        self.emit_checks.append(check)

    def assume(self, question: str, options: list[str], default: str, reason: str) -> str:
        # The engine's own bound (``RunContext.assume``): one record per question,
        # as the store keeps it.
        if options and default not in options:
            raise ValueError("default must be one of the options")
        if question not in self.assumed:
            self.assumed.append(question)
        return default


def input_file(folder: Path, artifact_id: str, name: str, content: bytes) -> InputFile:
    path = folder / name
    path.write_bytes(content)
    ref = ArtifactRef(
        artifact_id=artifact_id,
        schema=PLATFORM_DATASET,
        version=1,
        sha256=hashlib.sha256(content).hexdigest(),
        download_url="http://platform.test/a",
    )
    return InputFile(ref=ref, path=path)


def _table_seams() -> tuple[Any, ...]:
    """What the prelude and ``mapped`` compute through. A test that replaces one needs them run."""
    return (
        tables.answered,
        tables.read_table,
        tables.ask,
        tables.ask_one,
        tables.sources_of,
        derived.refresh_split,
        derived.refresh_split_and_findings,
        derived.recipe_of,
        *ops.OPS.values(),
    )


_UNPATCHED_SEAMS = _table_seams()
#: The state after the prelude, per set of inputs of this process, as bytes no test can change.
_after_prelude: dict[tuple[Any, ...], bytes] = {}


def _thawed(blob: bytes, inputs: list[InputFile], jobs: Any) -> tuple[StubCtx, Workspace]:
    """A private copy of a frozen state, for a run of its own with the files of the test."""
    ctx, ws = pickle.loads(blob)
    ctx.run_id = f"stub-run-{next(_runs)}"
    ctx.inputs = inputs
    ctx.jobs = jobs
    return ctx, ws


def prepared(
    folder: Path,
    *,
    kind: str = "explain",
    settings: dict[str, Any] | None = None,
    validation: bool = True,
    primary: bytes | None = None,
    local: bool = False,
    fresh: bool = False,
    away: bool = False,
    dataset: dict[str, Any] | None = None,
) -> tuple[StubCtx, Workspace]:
    """A workspace after the prelude, on the pair of small survey files (see ``pair``). With
    ``local`` the primary stays on the researcher's machine and a runner reads it there.

    The prelude runs once per set of inputs and each call gets its own copy of the result. It runs
    again with ``fresh`` (a test of two runs) and whenever a test has replaced what it computes
    through, so a patch always reaches it."""
    content = primary or pair.primary_csv()
    own = input_file(folder, "in-primary", "survey_2025.csv", content)
    files = [] if local else [own]
    params = {
        **case_params(
            "How does the work setting relate to job satisfaction?"
            if kind != "explore_dataset"
            else None,
            kind=kind,
            intent="Understand what drives developer satisfaction",
        ),
        "dataset": {
            "original_filename": "survey_2025.csv",
            "name": "Survey 2025",
            **(dataset or {}),
            **(
                {
                    "storage": "local",
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "dataset_version_id": "dv-local",
                }
                if local
                else {}
            ),
        },
    }
    if validation:
        files.append(input_file(folder, "in-validation", "survey_2026.csv", pair.validation_csv()))
        params[EXTRA_SOURCES_PARAM] = [
            {
                "artifact_id": "in-validation",
                "role": "validation",
                "filename": "survey_2026.csv",
                "licence": "ODbL-1.0",
            }
        ]
    jobs = runner_jobs(own.path) if local else None
    key = (
        kind,
        json.dumps(settings or {}, sort_keys=True),
        validation,
        content,
        local,
        away,
        json.dumps(dataset or {}, sort_keys=True),
    )
    shared = not fresh and _table_seams() == _UNPATCHED_SEAMS
    if shared and key in _after_prelude:
        return _thawed(_after_prelude[key], files, jobs)
    ctx = StubCtx(
        DatasetSettings(split_effect_size=0.5, **(settings or {})),
        params,
        files,
    )
    ctx.jobs = jobs
    if away:
        ctx.request.interaction_mode = InteractionMode.auto
    ws = Workspace(ctx)  # type: ignore[arg-type]  # a stub of the parts the code reads
    with bound_workspace(ws):
        for step in PRELUDE:
            step(ctx, ws)  # type: ignore[arg-type]
        screen.settle(ctx, ws)  # type: ignore[arg-type]  # records the screening the prelude began
    if not shared:
        return ctx, ws
    ctx.inputs, ctx.jobs = [], None  # the files and the runner belong to this test
    _after_prelude[key] = pickle.dumps((ctx, ws))
    return _thawed(_after_prelude[key], files, jobs)


def call(ctx: StubCtx, ws: Workspace, name: str, **args: Any) -> Any:
    """Run the tool ``name`` on the workspace, as the agent loop does without the pipeline."""
    from logos_dataset.tools import dataset_tools

    held = next(t for t in dataset_tools() if t.tool.name == name)
    # the answer ``as_researcher`` stands on is held by the run as a real gate's is
    answered(ctx, option_id="approve", label="approve", text="", by="researcher", gate_id="test")
    with bound_workspace(ws):
        if not held.defers:  # the loop settles a deferred screening before any other call
            screen.settle(ctx, ws)
        return held.tool.run(ctx, held.tool.args(**args))  # type: ignore[operator]


def asks(ws: Workspace, question: str) -> None:
    """The researcher's own question of the run is ``question``, as the prelude stores it."""
    put(ws, "intent", {**ws.get("intent"), "objective": question, "problem": question})


@contextmanager
def as_researcher() -> Iterator[None]:
    """Run the calls inside as an action the researcher approved after seeing it."""
    token = _answered_by.set("researcher")
    with under_answer("gate:test"):
        try:
            yield
        finally:
            _answered_by.reset(token)


def confirmed(ctx: StubCtx, ws: Workspace, check_id: str) -> None:
    """The researcher says the rule of ``check_id`` is true of the data: it may now cut a value."""
    with as_researcher():
        assert call(ctx, ws, "confirm_rule", check_id=check_id)["confirmed"] is True


def one_row(ctx: StubCtx, ws: Workspace, **fields: Any) -> Any:
    """``set_dictionary_row`` with a single entry."""
    return call(ctx, ws, "set_dictionary_row", rows=[fields])


def one_check(ctx: StubCtx, ws: Workspace, **fields: Any) -> Any:
    """``propose_check`` with a single entry."""
    return call(ctx, ws, "propose_check", checks=[fields])


def with_codebook(ws) -> None:
    """The run read a codebook, so a rule may carry the mark codebook."""
    stated(ws, "a passage of the codebook")


def stated(ws, *values: Any) -> str:
    """A passage stating ``values`` in the part about each column, added to what the run read: a
    codebook rule's quote. A test of a passage about another column writes its own text."""
    documented = "; ".join(str(v) for v in values)
    quote = " ".join(f"{c}: the documented values are {documented}." for c in columns_of(ws))
    held = ws.get(DOCUMENTS) or []
    record = {
        "id": f"doc{len(held) + 1}",
        "filename": "book.pdf",
        "kind": "codebook",
        "sha256": "0" * 64,
        "chars": len(quote),
        "text": quote,
    }
    put(ws, DOCUMENTS, [*held, record])
    return quote


def with_row(ws, column: str, **fields):
    rows = [{**r, **fields} if r["column"] == column else r for r in dictionary_of(ws)]
    put(ws, "dictionary", rows)


def meanings(ws) -> None:
    """Every column has a meaning a model wrote; the key is not confirmed yet."""
    rows = [
        {
            **r,
            "meaning": r["meaning"] or f"what {r['column']} holds",
            # every column except a key has a time axis; unknown is allowed
            **({"time_axis": r.get("time_axis") or "unknown"} if r["role"] != "key" else {}),
            **(
                {"unit": f"unit of {r['column']}"}
                if r["type"] == "numeric" and r["role"] != "key" and not r.get("unit")
                else {}
            ),
            "source_marks": {
                **r["source_marks"],
                "meaning": r["source_marks"].get("meaning", "model"),
                **({"unit": "model"} if r["type"] == "numeric" else {}),
                **({"time_axis": "model"} if r["role"] != "key" else {}),
            },
        }
        for r in dictionary_of(ws)
    ]
    put(ws, "dictionary", rows)


#: The state ``mapped`` leaves, per state it starts from in this process, as bytes.
_after_mapped: dict[bytes, bytes] = {}


def _mapped_parts(ctx: StubCtx, ws: Workspace) -> dict[str, Any]:
    """What ``mapped`` can change on the context and the workspace."""
    return {
        "files": ctx.files,
        "uploads": ctx.uploads,
        "assumed": ctx.assumed,
        "versions": ws._versions,
        "user_puts": ws._user_puts,
        "put_log": ws._put_log,
    }


def mapped(ctx, ws, *, fresh: bool = False) -> None:
    """The question mapped, the outcome defined, the split decided.

    The computation runs once per state it starts from and each later call gets its own copy of
    the result. It runs again with ``fresh``, on a run with a runner or a journal, and whenever a
    test has replaced what it computes through, so a patch always reaches it."""
    if fresh or ctx.jobs is not None or ws._journal is not None:
        return _map(ctx, ws)
    if _table_seams() != _UNPATCHED_SEAMS:
        return _map(ctx, ws)
    before = (_mapped_parts(ctx, ws), ctx.settings, ctx.params, _answered_by.get())
    key = hashlib.sha256(pickle.dumps(before)).digest()
    if key not in _after_mapped:
        _map(ctx, ws)
        _after_mapped[key] = pickle.dumps(_mapped_parts(ctx, ws))
        return None
    parts = pickle.loads(_after_mapped[key])
    ctx.files, ctx.uploads, ctx.assumed = parts["files"], parts["uploads"], parts["assumed"]
    ws._versions, ws._user_puts = parts["versions"], parts["user_puts"]
    ws._put_log = parts["put_log"]
    return None


def _map(ctx, ws) -> None:
    meanings(ws)
    call(
        ctx,
        ws,
        "map_question",
        question="How does the work setting relate to job satisfaction?",
        requirements=[
            {
                "label": "exposure",
                "kind": "exposure",
                "columns": ["RemoteWork"],
                "coverage": "exact",
            },
            {"label": "outcome", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
        ],
    )
    put(ws, "outcome", {"column": "JobSat", "question_id": None, "concerns": []})
    derived.refresh_split(ctx, ws)
    screen.settle(ctx, ws)


def per_batch(fake: Callable[..., None]) -> Callable[..., None]:
    """A stand-in for ``describe.describe_batches`` that gives each batch to ``fake(ctx, client,
    card, names, notes, log)``, ``describe_parallel`` of them at a time in threads, as the model
    calls of the real one wait side by side."""

    def run(ctx, client, card, batches, notes, logs, documentation=None) -> None:
        def one(position: int) -> None:
            ctx.checkpoint()
            fake(ctx, client, card, batches[position], notes, logs[position])

        width = min(ctx.settings.describe_parallel, len(batches))
        if width > 1:
            with ThreadPoolExecutor(max_workers=width) as pool:
                list(pool.map(one, range(len(batches))))
        else:
            for position in range(len(batches)):
                one(position)

    return run
