"""Builders for runner tests: a seeded survey file and its data card."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from logos_contract import paths as wire
from logos_contract.artifacts import (
    DataCard,
    DataSource,
    Split,
    Summary,
    ValueLabel,
    Variable,
)
from logos_contract.paths import SERVICE_KEY_HEADER
from logos_tables.split import exploration_mask, mask_sha256

from logos_runner.worker import Worker

N_ROWS = 800
TRUE_EFFECT = 6.0
FILENAME = "survey.csv"
SEED = 11


def survey(n: int = N_ROWS, seed: int = 5) -> pd.DataFrame:
    """Outcome y = 10 + 6 * (group == b) + 0.5 * age + noise, 5% coded -99 (half as "-99.0")."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["a", "b"], n)
    age = rng.normal(40, 10, n).round(1)
    y = 10 + TRUE_EFFECT * (group == "b") + 0.5 * age + rng.normal(0, 3, n)
    cells = [f"{v:.3f}" for v in y]
    for i in rng.choice(n, n // 20, replace=False):
        cells[i] = "-99" if i % 2 else "-99.0"
    liked = np.where(rng.random(n) < 0.3 + 0.2 * (group == "b"), "yes", "no")
    return pd.DataFrame({"group": group, "age": age.astype(str), "y": cells, "liked": liked})


def write_csv(frame: pd.DataFrame, folder: Path) -> tuple[Path, str]:
    path = folder / FILENAME
    frame.to_csv(path, index=False)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _variable(name: str, position: int, measure: str, values=(), missing=()) -> Variable:
    return Variable(
        name=name,
        position=position,
        type="numeric" if measure == "scale" else "string",
        measure=measure,
        measure_source="code",
        values=[ValueLabel(value=v) for v in values],
        missing_values=list(missing),
        summary=Summary(n_valid=N_ROWS, n_missing=0),
    )


def make_card(
    sha256: str, n_rows: int = N_ROWS, min_cell: int = 5, digest: bool = True
) -> DataCard:
    split = Split(seed=SEED, exploration_fraction=0.3, n_exploration=0, n_confirmation=0)
    mask = exploration_mask(n_rows, split)
    split = split.model_copy(
        update={
            "n_exploration": int(mask.sum()),
            "n_confirmation": int((~mask).sum()),
            "mask_sha256": mask_sha256(mask) if digest else None,
        }
    )
    return DataCard(
        title="Survey",
        n_rows=n_rows,
        n_columns=4,
        min_cell=min_cell,
        source=DataSource(filename=FILENAME, format="csv", sha256=sha256),
        variables=[
            _variable("group", 0, "nominal", ["a", "b"]),
            _variable("age", 1, "scale"),
            _variable("y", 2, "scale", missing=["-99"]),
            _variable("liked", 3, "nominal", ["no", "yes"]),
        ],
        split=split,
    )


JOB_ID = "11111111-2222-3333-4444-555555555555"
VERSION = "00000000-0000-0000-0000-000000000001"
SERVICE_KEY = "runner-service-key"


class FakePlatform:
    """The Platform's runner routes for one queued job: the claim, the job's stored file and the
    result; then no job (204). It records the service key each call carried."""

    def __init__(self, request, path: Path | None = None):
        self.body = {"job_id": JOB_ID, "request": request.model_dump(mode="json", by_alias=True)}
        self.path = path
        self.queued = True
        self.results: list[dict] = []
        self.keys: set[str | None] = set()

    def handle(self, http: httpx.Request) -> httpx.Response:
        self.keys.add(http.headers.get(SERVICE_KEY_HEADER))
        if http.url.path == wire.RUNNER_CLAIM:
            if not self.queued:
                return httpx.Response(204)
            self.queued = False
            return httpx.Response(200, json=self.body)
        if http.url.path == wire.RUNNER_DATASET.format(job_id=JOB_ID) and self.path is not None:
            return httpx.Response(200, content=self.path.read_bytes())
        if http.url.path == wire.RUNNER_RESULT.format(job_id=JOB_ID):
            self.results.append(json.loads(http.content))
            return httpx.Response(200, json={"job_id": JOB_ID, "state": "finished"})
        return httpx.Response(404)

    def worker(self) -> Worker:
        client = httpx.Client(
            base_url="http://platform",
            headers={SERVICE_KEY_HEADER: SERVICE_KEY},
            transport=httpx.MockTransport(self.handle),
        )
        return Worker(client)
