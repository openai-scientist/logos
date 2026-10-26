"""Register a file that stays on this machine: send the Platform its metadata, keep the path."""

from __future__ import annotations

from pathlib import Path

import httpx
from logos_contract import LocalDatasetRegistered, LocalDatasetRegistration
from logos_contract import paths as wire
from logos_contract.artifacts.dataset import Disclosure
from logos_tables.reading import read_dataset

from logos_runner.datasets import DatasetList, LocalDataset
from logos_runner.disclosure import round_count
from logos_runner.execute import file_sha256


def register(
    client: httpx.Client,
    datasets: DatasetList,
    path: Path,
    name: str,
    dataset_id: str | None = None,
    disclosure: Disclosure = "standard",
) -> LocalDatasetRegistered:
    """Read ``path`` here, post the registration and save the path under the new version id.

    Raises ``TableError`` for an unreadable file and ``httpx.HTTPError`` for a refused call."""
    path = path.resolve()
    sha256 = file_sha256(path)
    frame = read_dataset(path, path.name).frame
    rows = len(frame)
    body = LocalDatasetRegistration(
        name=name,
        dataset_id=dataset_id,
        original_filename=path.name,
        sha256=sha256,
        size_bytes=path.stat().st_size,
        row_count=round_count(rows) if disclosure == "strict" else rows,
        column_names=[str(c) for c in frame.columns],
        disclosure=disclosure,
    )
    response = client.post(wire.RUNNER_DATASETS, json=body.model_dump(mode="json"))
    response.raise_for_status()
    registered = LocalDatasetRegistered.model_validate(response.json())
    datasets.add(
        registered.dataset_version_id,
        LocalDataset(path=str(path), sha256=sha256, disclosure=disclosure),
    )
    return registered
