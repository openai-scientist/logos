"""Helpers that tests of several files share."""

import hashlib
import itertools
from pathlib import Path
from typing import Any

from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET
from logos_contract.artifacts import DataSource
from logos_contract.runs import ArtifactRef
from logos_engine import InputFile
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.store import encode

from logos_dataset import derived
from logos_dataset.prelude import PRELUDE
from logos_dataset.settings import DatasetSettings
from logos_dataset.workspace import dictionary_of, put
from tests.fakes import case_params
from tests.fixtures import pair


def dataset_params(content: bytes, **extra) -> dict:
    return {
        **case_params(),
        "dataset": {
            "original_filename": "so.zip",
            "name": "SO survey",
            "description": "A survey of developers.",
            "dataset_version_id": "dv-1",
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        },
        **extra,
    }


def published(h, schema_id: str) -> bytes:
    """The last upload of this schema: a gate uploads its drafts earlier."""
    return [c for m, c in h.platform.artifacts.values() if m.schema_id == schema_id][-1]


def source_frame():
    return DataSource(filename="t.csv", format="csv", sha256="0" * 64)


_runs = itertools.count(1)


class StubCtx:
    """What the prelude, the tools and the checks use of a run context, kept in memory."""

    engine_key = "dataset"

    def __init__(self, settings: DatasetSettings, params: dict[str, Any], inputs: list[InputFile]):
        self.run_id = f"stub-run-{next(_runs)}"
        self.settings = settings
        self.params = params
        self.inputs = inputs
        self.files: dict[str, bytes] = {}

    def input(self, schema_id: str) -> InputFile | None:
        return next((i for i in self.inputs if i.ref.schema_id == schema_id), None)

    def write(self, name: str, value: Any) -> None:
        self.files[name] = encode(value)

    def read_bytes(self, step_key: str, name: str) -> bytes:
        return self.files[name]

    def checkpoint(self) -> None:
        return None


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


def prepared(
    folder: Path,
    *,
    kind: str = "explain",
    settings: dict[str, Any] | None = None,
    validation: bool = True,
    primary: bytes | None = None,
) -> tuple[StubCtx, Workspace]:
    """A workspace after the prelude, on the pair of small survey files (see ``pair``)."""
    files = [input_file(folder, "in-primary", "survey_2025.csv", primary or pair.primary_csv())]
    params = {
        **case_params(
            "How does the work setting relate to job satisfaction?"
            if kind != "explore_dataset"
            else None,
            kind=kind,
            intent="Understand what drives developer satisfaction",
        ),
        "dataset": {"original_filename": "survey_2025.csv", "name": "Survey 2025"},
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
    ctx = StubCtx(DatasetSettings(split_effect_size=0.5, **(settings or {})), params, files)
    ws = Workspace(ctx)  # type: ignore[arg-type]  # a stub of the parts the code reads
    with bound_workspace(ws):
        for step in PRELUDE:
            step(ctx, ws)  # type: ignore[arg-type]
    return ctx, ws


def call(ctx: StubCtx, ws: Workspace, name: str, **args: Any) -> Any:
    """Run the tool ``name`` on the workspace, as the agent loop does without the pipeline."""
    from logos_dataset.tools import dataset_tools

    held = next(t for t in dataset_tools() if t.tool.name == name)
    with bound_workspace(ws):
        return held.tool.run(ctx, held.tool.args(**args))  # type: ignore[operator]


def with_row(ws, column: str, **fields):
    rows = [{**r, **fields} if r["column"] == column else r for r in dictionary_of(ws)]
    put(ws, "dictionary", rows)


def meanings(ws) -> None:
    """Every column has a meaning a model wrote; the key is not confirmed yet."""
    rows = [
        {
            **r,
            "meaning": r["meaning"] or f"what {r['column']} holds",
            **(
                {"unit": f"unit of {r['column']}"}
                if r["type"] == "numeric" and r["role"] != "key" and not r.get("unit")
                else {}
            ),
            "source_marks": {
                **r["source_marks"],
                "meaning": r["source_marks"].get("meaning", "model"),
                **({"unit": "model"} if r["type"] == "numeric" else {}),
            },
        }
        for r in dictionary_of(ws)
    ]
    put(ws, "dictionary", rows)


def mapped(ctx, ws) -> None:
    """The question mapped, the outcome defined, the split decided."""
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
