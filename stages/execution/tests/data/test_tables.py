import numpy as np
import pandas as pd
import pytest
from logos_contract import DatasetSnapshot
from logos_contract.jobs import TableAsk, TableCall
from logos_tables.ops import answer
from logos_tables.split import CONFIRMATION, RESERVE, mask_digest, split_labels

from logos_execution.data.tables import load_primary, part_labels, split_unit
from logos_execution.exploration import crossing_gap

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


def test_the_labels_are_the_split_of_the_primary_file(csv):
    frame = load_primary(csv, "table.csv", _snapshot([]))
    labels = part_labels(frame, _snapshot([]))
    expected = split_labels(200, SHA, {"confirmation": 0.8, "reserve": 0.2})
    assert mask_digest(labels) == mask_digest(expected)
    assert set(np.unique(labels)) == {CONFIRMATION, RESERVE}


def _by_unit(unit: str | None = "site") -> DatasetSnapshot:
    snapshot = _snapshot([])
    return snapshot.model_copy(
        update={"split": {**snapshot.split, "method": "by_unit", "unit_column": unit}}
    )


@pytest.fixture
def clustered_csv(tmp_path):
    path = tmp_path / "clustered.csv"
    rows = [f"{i},s{i // 2},{i % 7}" for i in range(400)]
    path.write_text("id,site,score\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_the_labels_of_a_split_by_unit_keep_every_unit_in_one_part(clustered_csv):
    snapshot = _by_unit()
    frame = load_primary(clustered_csv, "clustered.csv", snapshot)
    labels = part_labels(frame, snapshot)
    expected = split_labels(400, SHA, snapshot.split["fractions"], frame["site"])
    assert mask_digest(labels) == mask_digest(expected)
    assert pd.Series(labels).groupby(frame["site"].to_numpy()).nunique().max() == 1
    by_row = part_labels(frame, _snapshot([]))  # positive control: the row draw splits units
    assert pd.Series(by_row).groupby(frame["site"].to_numpy()).nunique().max() == 2
    assert split_unit(snapshot) == "site" and split_unit(_snapshot([])) is None
    assert crossing_gap(frame, labels) is None
    assert crossing_gap(frame, by_row) is not None


def test_the_labels_leave_out_the_outcomes_the_dataset_stage_left_out(tmp_path):
    rng = np.random.default_rng(2)
    base = pd.DataFrame(
        {
            "a": rng.normal(size=600).round(3),
            "b": rng.normal(size=600).round(3),
            "y": rng.integers(0, 9, 600),
        }
    )
    copies = base.iloc[:20].assign(y=lambda d: d["y"] + 1)
    path = tmp_path / "copies.csv"
    pd.concat([base, copies], ignore_index=True).to_csv(path, index=False)
    plain = _snapshot([])
    fractions = plain.split["fractions"]
    named = plain.model_copy(update={"split": {**plain.split, "outcomes": ["y"]}})
    frame = load_primary(path, "copies.csv", named)
    labels = part_labels(frame, named)
    expected = split_labels(len(frame), SHA, fractions, None, frame, ["y"])
    assert mask_digest(labels) == mask_digest(expected)
    assert mask_digest(labels) != mask_digest(part_labels(frame, plain))  # positive control


def _copies_csv(path):
    rng = np.random.default_rng(5)
    base = pd.DataFrame(
        {
            "row_id": np.arange(5000),
            "age": rng.integers(18, 80, 5000),
            "pay": rng.normal(50, 10, 5000).round(3),
            "hours": rng.normal(40, 5, 5000).round(3),
        }
    )
    again = base.iloc[:45].copy()
    again["row_id"] = np.arange(5000, 5045)  # the same record entered again under a new number
    pd.concat([base, again], ignore_index=True).to_csv(path, index=False)
    return path


def test_the_labels_of_a_table_with_copies_agree_with_the_digest_the_split_was_recorded_with(
    tmp_path,
):
    snapshot = _snapshot([])
    frame = load_primary(_copies_csv(tmp_path / "copies.csv"), "copies.csv", snapshot)
    fractions = snapshot.split["fractions"]
    split = {"seed_sha256": SHA, "fractions": fractions}
    call = TableCall(op="complete", args={"groups": [["pay"]], "split": split})
    (recorded,) = answer(frame, TableAsk(filename="copies.csv", calls=[call]))
    labels = part_labels(frame, snapshot)
    assert len(frame) == 5045 and mask_digest(labels) == recorded["mask_digest"]
    assert recorded["overlap"] == {"units": 0, "copies": 0}
    # Positive control: drawn row by row, the table gives another digest.
    assert mask_digest(split_labels(len(frame), SHA, fractions)) != recorded["mask_digest"]
