"""A committed run laid out as a saved run, for the tests that read a chain from files."""

import shutil
from pathlib import Path

import pytest

_FIXTURE = Path(__file__).parents[1] / "fixtures" / "so2025"
_SAVED_NAMES = {
    "dataset_snapshot.json": "dataset.snapshot.v1.json",
    "analysis_plan.json": "experiment_design.plan.v1.json",
    "evidence_bundle.json": "execution.bundle.v1.json",
    "hypothesis_set.json": "hypothesis.set.v1.json",
    "literature_base.json": "hypothesis.literature_base.v1.json",
    "lock.json": "experiment_design.lock.v1.json",
}


@pytest.fixture
def committed_objects(tmp_path: Path) -> Path:
    """The ``objects`` folder of a saved run, with the outputs of the committed survey run."""
    folder = tmp_path / "objects"
    folder.mkdir()
    for committed, saved in _SAVED_NAMES.items():
        shutil.copy(_FIXTURE / committed, folder / saved)
    return folder
