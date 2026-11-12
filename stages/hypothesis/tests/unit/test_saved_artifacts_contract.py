"""The artifacts a live run of the hypothesis stage saved, read and written back by their contract
models. The files in ``fixtures/live`` are copies of the saved objects; they hold aggregates and
text, never a data row."""

import json
from pathlib import Path
from typing import Any

import pytest
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    DatasetSnapshot,
    HypothesisSet,
    LiteratureBase,
    content_hash,
)

LIVE = Path(__file__).resolve().parents[1] / "fixtures" / "live"
SET = "hypothesis.set.v1.json"
SNAPSHOT = "dataset.snapshot.v1.json"
LITERATURE_BASE = "hypothesis.literature_base.v1.json"
SAVED = {SET: HypothesisSet, LITERATURE_BASE: LiteratureBase, SNAPSHOT: DatasetSnapshot}
each_artifact = pytest.mark.parametrize(("name", "model"), SAVED.items(), ids=list(SAVED))


def _differences(saved: Any, written: Any, path: str = "$") -> list[str]:
    """Where two loaded JSON values differ, as paths, so a failure on a large file stays short."""
    if isinstance(saved, dict) and isinstance(written, dict):
        found: list[str] = []
        for key in sorted(saved.keys() | written.keys()):
            if key in saved and key in written:
                found += _differences(saved[key], written[key], f"{path}.{key}")
            else:
                found.append(f"{path}.{key}: only in the {'file' if key in saved else 'dump'}")
        return found
    if isinstance(saved, list) and isinstance(written, list) and len(saved) == len(written):
        return [
            line
            for i, pair in enumerate(zip(saved, written, strict=True))
            for line in _differences(*pair, f"{path}[{i}]")
        ]
    if saved == written:
        return []
    return [f"{path}: file {str(saved)[:60]!r}, dump {str(written)[:60]!r}"]


@each_artifact
def test_each_saved_artifact_validates_with_the_contract_model_of_its_schema_id(name, model):
    assert name == HANDOFF_SCHEMAS[model].replace("/", ".") + ".json"
    model.model_validate_json((LIVE / name).read_bytes())


@each_artifact
def test_the_dump_of_each_saved_artifact_equals_the_file_with_no_field_added_dropped_or_changed(
    name, model
):
    """The dump keeps every default (no field is excluded) and is compared with the file as
    loaded, so key order and spacing do not count: a field the model adds, drops or changes
    does."""
    raw = (LIVE / name).read_bytes()
    written = json.loads(model.model_validate_json(raw).model_dump_json())
    assert _differences(json.loads(raw), written) == []


def test_every_hypothesis_of_the_saved_set_has_an_inquiry_and_an_exploration_trace():
    saved = json.loads((LIVE / SET).read_bytes())
    assert saved["hypotheses"]
    for entry in saved["hypotheses"]:
        assert entry["inquiry"]["rivals"] and entry["inquiry"]["stakes"], entry["id"]
        assert entry["exploration"]["scan_id"], entry["id"]


def test_the_saved_set_is_pinned_to_the_saved_snapshot_and_literature_base():
    saved = HypothesisSet.model_validate_json((LIVE / SET).read_bytes())
    snapshot = DatasetSnapshot.model_validate_json((LIVE / SNAPSHOT).read_bytes())
    base = LiteratureBase.model_validate_json((LIVE / LITERATURE_BASE).read_bytes())
    assert saved.pinned == {snapshot.id: content_hash(snapshot), base.id: content_hash(base)}
