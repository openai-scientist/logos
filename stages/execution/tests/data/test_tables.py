import numpy as np
import pandas as pd
import pytest
from logos_contract import DatasetSnapshot
from logos_tables.split import CONFIRMATION, RESERVE, mask_digest, split_labels

from logos_execution.data.tables import load_primary, load_validation, part_labels, part_rows

SHA = "ab" * 32


def _snapshot(steps: list[dict]) -> DatasetSnapshot:
    return DatasetSnapshot(
        id="snap",
        version=1,
        fitness="fit",
        sources=[{"id": "primary", "role": "primary", "sha256": SHA}],
        source_roles={"primary": "primary"},
        cleaning_recipe={"steps": steps},
        split={"fractions": {"confirmation": 0.8, "reserve": 0.2}},
    )


@pytest.fixture
def csv(tmp_path):
    path = tmp_path / "table.csv"
    rows = [f"{i},{'-99' if i % 10 == 0 else i},NA" for i in range(200)]
    path.write_text("id,score,note\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_the_primary_table_is_read_missing_and_cleaned(csv):
    steps = [{"kind": "set_missing_codes", "column": "score", "cites": "a1", "codes": ["-99"]}]
    frame = load_primary(csv, "table.csv", _snapshot(steps))
    assert frame["note"].isna().all()
    assert frame["score"].isna().sum() == 20


def test_a_snapshot_without_steps_leaves_the_table_as_stored(csv):
    frame = load_primary(csv, "table.csv", _snapshot([]))
    assert frame["score"].isna().sum() == 0
    assert frame["note"].isna().all()


def test_the_validation_table_is_not_cleaned(csv):
    frame = load_validation(csv, "table.csv")
    assert frame["score"].isna().sum() == 0
    assert len(frame) == 200


def test_the_labels_are_the_split_of_the_primary_file(csv):
    frame = load_primary(csv, "table.csv", _snapshot([]))
    labels = part_labels(frame, _snapshot([]))
    expected = split_labels(200, SHA, {"confirmation": 0.8, "reserve": 0.2})
    assert mask_digest(labels) == mask_digest(expected)
    assert set(np.unique(labels)) == {CONFIRMATION, RESERVE}


def test_rows_of_a_part_by_name():
    labels = np.array([0, 1, 2, 1], dtype=np.int8)
    assert part_rows(labels, "confirmation").tolist() == [False, True, False, True]
    assert part_rows(labels, "reserve").tolist() == [False, False, True, False]
    assert part_rows(labels, "exploration").tolist() == [True, False, False, False]
    assert part_rows(labels, "all").all()
    with pytest.raises(ValueError, match="unknown part"):
        part_rows(labels, "other")


def test_a_snapshot_without_a_primary_source_is_refused():
    bare = DatasetSnapshot(id="snap", version=1, fitness="fit", split={"fractions": {}})
    with pytest.raises(ValueError, match="primary"):
        part_labels(pd.DataFrame({"a": [1]}), bare)
