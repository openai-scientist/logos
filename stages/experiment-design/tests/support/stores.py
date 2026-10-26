"""A small run workspace for unit tests of the science."""

import json

from logos_experiment_design.config import RunConfig
from logos_experiment_design.persistence.store import RunStore


def store_for(tmp_path):
    source = tmp_path / "hypothesis.md"
    source.write_text("Exact hypothesis: compare two measurements.\n", encoding="utf-8")
    return RunStore.create(tmp_path / "runs", [source], {"run": RunConfig().model_dump()}, {})


DESCRIPTOR = {
    "dataset_version_id": "v1",
    "version_number": 3,
    "original_filename": "my-data.csv",
    "sha256": "a" * 64,
    "row_count": 10,
    "source_type": "upload",
    "download_url": "https://signed.example/secret-token",
}


def store(tmp_path, evidence="Prior work compares against BaselineX (https://ex.test/bx).\n"):
    hypothesis = tmp_path / "hypothesis.md"
    hypothesis.write_text("## H1: a claim\n", encoding="utf-8")
    card = tmp_path / "evidence.md"
    card.write_text(evidence, encoding="utf-8")
    descriptor = tmp_path / "dataset-abc.json"
    descriptor.write_text(json.dumps(DESCRIPTOR), encoding="utf-8")
    return RunStore.create(
        tmp_path / "runs", [hypothesis, card, descriptor], {"run": RunConfig().model_dump()}, {}
    )
