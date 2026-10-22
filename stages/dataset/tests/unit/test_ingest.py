"""The ingest step on files that a Stata or SPSS user can really hold."""

from types import SimpleNamespace

import pandas as pd
import pyreadstat
import pytest
from logos_contract import PLATFORM_DATASET
from logos_engine import StepError

from logos_dataset.reading import read_dataset
from logos_dataset.steps import ingest


def _ctx(path, filename):
    return SimpleNamespace(
        input=lambda kind: SimpleNamespace(path=path) if kind == PLATFORM_DATASET else None,
        params={"dataset": {"original_filename": filename}},
        settings=SimpleNamespace(max_unpacked_bytes=10**9),
    )


@pytest.fixture
def tagged_dta(tmp_path):
    path = tmp_path / "tagged.dta"
    frame = pd.DataFrame({"x": [1.0, 2.0, "a", "b", 5.0], "y": [1, 2, 3, 4, 5]})
    pyreadstat.write_dta(frame, str(path), missing_user_values={"x": ["a", "b"]})
    return path


def test_stata_tagged_missing_values_are_missing_and_listed_as_codes(tagged_dta):
    loaded = read_dataset(tagged_dta, "tagged.dta")
    assert loaded.frame["x"].dtype.kind == "f"
    assert loaded.frame["x"].isna().tolist() == [False, False, True, True, False]
    assert loaded.user_missing["x"] == [".a", ".b"]


def test_ingest_writes_a_stata_file_with_tagged_missing_values(tagged_dta):
    result = ingest.run(_ctx(tagged_dta, "tagged.dta"))
    assert result.outputs[ingest.TABLE][:4] == b"PAR1"
    assert result.outputs[ingest.INGEST]["user_missing"]["x"] == [".a", ".b"]


def test_a_table_that_cannot_be_stored_is_a_validation_error(tmp_path, monkeypatch):
    path = tmp_path / "ok.csv"
    path.write_text("a\n1\n", "utf-8")

    def broken(self, *args, **kwargs):
        raise ValueError("cannot convert")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken)
    with pytest.raises(StepError, match="could not be stored") as caught:
        ingest.run(_ctx(path, "ok.csv"))
    assert caught.value.code == "VALIDATION_ERROR"
