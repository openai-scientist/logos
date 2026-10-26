import json
import os
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.handoff import DatasetSnapshot

from logos_eval.so_survey import SOURCES, Source, facts, fetch, snapshot

PRO = "I am a developer by profession"


def _tiny() -> pd.DataFrame:
    rows = [
        (PRO, "Employed", "Remote", 7.0, 50000.0, 5, 3, "A"),
        (PRO, "Employed", "In-person", 6.0, 500.0, 2, 4, "A"),
        (PRO, "Employed", "Hybrid", 5.0, 2_000_000.0, 9, 1, "B"),
        ("Student", "Employed", "Remote", 5.0, 40000.0, 1, 1, "B"),
        (PRO, "Employed", "Remote", None, 60000.0, None, 2, None),
    ]
    cols = [
        "MainBranch", "Employment", "RemoteWork", "JobSat", "ConvertedCompYearly",
        "WorkExp", "YearsCode", "Country",
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


def test_facts_on_a_tiny_frame():
    f = facts(_tiny())
    assert f["rows"] == 5 and f["pro_employed"] == 4
    assert f["h1_rows"] == 2 and f["h1_remote"] == 1 and f["h1_in_person"] == 1
    assert f["h2_rows"] == 2
    assert f["workexp_gt_yearscode"] == 2
    assert f["pay_under_1000"] == 1 and f["pay_over_1m"] == 1
    assert f["countries"] == 2 and f["countries_under_10"] == 2


def test_fetch_rejects_a_file_with_the_wrong_hash(tmp_path):
    (tmp_path / "so2025.csv").write_text("not the survey")
    with pytest.raises(ValueError) as error:
        fetch(tmp_path, "2025")
    assert SOURCES["2025"].sha256 in str(error.value)


def test_fetch_keeps_an_existing_file_with_the_right_hash(tmp_path, monkeypatch):
    body = b"a,b\n1,2\n"
    import hashlib

    monkeypatch.setitem(SOURCES, "2025", Source("unused", hashlib.sha256(body).hexdigest(), 1))
    (tmp_path / "so2025.csv").write_bytes(body)
    assert fetch(tmp_path, "2025") == tmp_path / "so2025.csv"


def _cache() -> Path:
    return Path(os.environ["LOGOS_SO_CACHE"])


@pytest.mark.live
@pytest.mark.skipif("LOGOS_SO_CACHE" not in os.environ, reason="LOGOS_SO_CACHE is not set")
def test_2025_file_matches_the_measured_facts():
    frame = pd.read_csv(fetch(_cache(), "2025"), encoding="utf-8", low_memory=False)
    f = facts(frame)
    assert (f["rows"], f["pro_employed"], f["h1_rows"], f["h2_rows"]) == (49191, 28774, 10179, 7894)
    assert (f["h1_remote"], f["h1_in_person"]) == (6831, 3348)
    assert (f["workexp_gt_yearscode"], f["pay_under_1000"], f["pay_over_1m"]) == (3564, 724, 46)
    assert (f["countries"], f["countries_under_10"]) == (177, 63)


@pytest.mark.live
@pytest.mark.skipif("LOGOS_SO_CACHE" not in os.environ, reason="LOGOS_SO_CACHE is not set")
def test_2026_file_has_the_pinned_hash_and_row_count():
    frame = pd.read_csv(fetch(_cache(), "2026"), encoding="utf-8", low_memory=False)
    assert len(frame) == SOURCES["2026"].rows


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "so2025" / "dataset_snapshot.json"


def test_the_snapshot_of_a_tiny_frame_is_a_valid_dataset_snapshot():
    frame = _tiny()
    for column in ("ResponseId", "OrgSize", "EdLevel", "Age", "DevType", "ICorPM"):
        frame[column] = range(len(frame))
    snap = DatasetSnapshot.model_validate(snapshot(frame))
    assert snap.fitness == "fit_with_limits" and snap.question_map[0]["population_rows"] == 2
    coverage = {r["requirement"]: r["coverage"] for r in snap.question_map[0]["requirements"]}
    assert coverage["work setting"] == "exact" and coverage["working hours"] == "gap"


def test_the_committed_fixture_is_a_valid_dataset_snapshot_without_rows():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    DatasetSnapshot.model_validate(data)
    assert data["question_map"][0]["population_rows"] == 10179
    assert "respondent" in data["table_model"]["tables"][0]["unit"]


@pytest.mark.live
@pytest.mark.skipif("LOGOS_SO_CACHE" not in os.environ, reason="LOGOS_SO_CACHE is not set")
def test_the_committed_fixture_is_what_the_builder_makes_from_the_2025_file():
    frame = pd.read_csv(fetch(_cache(), "2025"), encoding="utf-8", low_memory=False)
    assert snapshot(frame) == json.loads(FIXTURE.read_text(encoding="utf-8"))
