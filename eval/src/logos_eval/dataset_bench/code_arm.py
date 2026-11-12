"""The code arm: the snapshot the dataset stage publishes with no model in the run.

The real prelude reads the table and the real table ops and firewall answer it. The host below is
only the storage a run keeps its files in; it answers no question, so the arm runs no model and
everything an agent would fill stays empty in the snapshot. The one exception is a table whose
defect only a question can show: the stage's own tool maps the question of its truth, with the
exposure, the outcome and the confounders, and that screens the table again.
"""

from __future__ import annotations

import hashlib
import itertools
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from logos_contract import PLATFORM_DATASET
from logos_contract.runs import ArtifactRef, InteractionMode
from logos_dataset import screen
from logos_dataset.handoff import build_snapshot
from logos_dataset.prelude import PRELUDE
from logos_dataset.settings import DatasetSettings
from logos_dataset.tools import dataset_tools
from logos_engine import InputFile, StepError
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.store import encode

from logos_eval.dataset_bench.score import GATE_LEVEL, score_table, stability
from logos_eval.dataset_bench.tables import CLEAN, BenchTable, TableSpec, Truth, build

_runs = itertools.count(1)
_FILENAME = "table.csv"
_ARTIFACT = "bench-primary"
_MAP_QUESTION = "map_question"
_DEFINE_OUTCOME = "define_outcome"
#: The tables run more than once: the first seed of each kind at its plainest level.
_REPEATED_LEVELS = (GATE_LEVEL, CLEAN)


class _Host:
    """The files of one run, in memory."""

    engine_key = "dataset"

    def __init__(self, settings: DatasetSettings, params: dict[str, Any], inputs: list[InputFile]):
        self.run_id = f"dataset-bench-{next(_runs)}"
        self.settings = settings
        self.params = params
        self.inputs = inputs
        self.files: dict[str, bytes] = {}
        self.request = SimpleNamespace(  # no researcher answers in this arm
            permission_policy=None, interaction_mode=InteractionMode.auto, stage_key="dataset"
        )

    def write(self, name: str, value: Any) -> None:
        self.files[name] = encode(value)

    def read_bytes(self, step_key: str, name: str) -> bytes:
        return self.files[name]

    def input(self, schema_id: str) -> InputFile | None:
        return next((i for i in self.inputs if i.ref.schema_id == schema_id), None)

    def checkpoint(self) -> None:
        return None


def _question(truth: Truth) -> str:
    return f"How does {truth.exposure} relate to {truth.outcome}?"


def _params(table: BenchTable) -> dict[str, Any]:
    truth = table.truth
    case = {
        "intent": {"kind": "explain", "text": "Find what explains the outcome of this table"},
        "problem": {"text": _question(truth), "source": "researcher"},
        "context": "",
        "domains": [truth.domain],
        "clarifications": [],
        "dataset_version_id": "dv-bench",
    }
    return {"case": case, "dataset": {"original_filename": _FILENAME, "name": truth.table_id}}


def _call(host: _Host, truth: Truth, name: str, **args: Any) -> None:
    tool = next(t.tool for t in dataset_tools() if t.tool.name == name)
    answer = tool.run(  # type: ignore[operator]
        host,  # type: ignore[arg-type]  # the tool reads settings and the files of the run only
        tool.args(**args),
    )
    if "error" in answer:
        raise RuntimeError(f"{truth.table_id}: {name} was refused: {answer['error']}")


def _map_question(host: _Host, ws: Workspace, truth: Truth) -> None:
    """Map the question of ``truth`` and define its outcome with the stage's own tools, then do
    the screening they leave for the next step, as the stage does before any other tool."""
    confounders = [name for name, column in truth.columns.items() if column.role == "confounder"]
    wanted = (
        ("exposure", [truth.exposure]),
        ("outcome", [truth.outcome]),
        ("covariate", confounders),
    )
    requirements = [
        {"label": kind, "kind": kind, "columns": columns, "coverage": "exact"}
        for kind, columns in wanted
    ]
    _call(host, truth, _MAP_QUESTION, question=_question(truth), requirements=requirements)
    _call(host, truth, _DEFINE_OUTCOME, column=truth.outcome)
    screen.settle(host, ws)  # type: ignore[arg-type]


def snapshot_of(table: BenchTable, folder: Path) -> dict[str, Any]:
    """The snapshot of ``table`` as JSON, built by the stage's own code."""
    content = table.csv()
    path = folder / f"{table.truth.table_id}.csv"
    path.write_bytes(content)
    ref = ArtifactRef(
        artifact_id=_ARTIFACT,
        schema=PLATFORM_DATASET,
        version=1,
        sha256=hashlib.sha256(content).hexdigest(),
        download_url="http://bench.invalid/table",
    )
    host = _Host(DatasetSettings(), _params(table), [InputFile(ref=ref, path=path)])
    ws = Workspace(host)  # type: ignore[arg-type]  # the prelude reads and writes files only
    with bound_workspace(ws):
        for step in PRELUDE:
            step(host, ws)  # type: ignore[arg-type]
        # the prelude screens on a thread and the stage records it as a derived object; with no
        # agent loop here, the arm records it itself
        screen.settle(host, ws)  # type: ignore[arg-type]
        if any(plant.needs_question for plant in table.truth.plants):
            _map_question(host, ws, table.truth)
        snapshot = build_snapshot(ws)
    path.unlink()
    return snapshot.model_dump(mode="json", by_alias=True)


def scored(job: tuple[TableSpec, int]) -> tuple[dict[str, Any], dict[str, int]]:
    """The score of one table and, for a table that is repeated, the stability of its snapshots
    (empty for any other). A worker process runs it, so it lives outside ``__main__``."""
    spec, repeats = job
    table = build(spec)
    repeated = spec.seed == 0 and spec.level in _REPEATED_LEVELS and repeats > 1
    try:
        with tempfile.TemporaryDirectory(prefix="dataset-bench-") as held:
            folder = Path(held)
            first = snapshot_of(table, folder)
            others = [snapshot_of(table, folder) for _ in range(repeats - 1)] if repeated else []
    except StepError as exc:  # its arguments do not survive the trip back from a worker process
        raise RuntimeError(f"{spec.table_id}: {exc.code}: {exc}") from None
    return score_table(first, table.truth), stability([first, *others]) if repeated else {}
