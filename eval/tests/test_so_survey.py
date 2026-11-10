import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, HypothesisSet, Lock, content_hash

from logos_eval.so_survey import SOURCES, Source, facts, fetch, hypothesis_set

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


def test_the_committed_snapshot_is_the_dataset_engine_output_without_rows():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    snap = DatasetSnapshot.model_validate(data)
    roles = {s["role"]: s for s in snap.sources}
    assert roles["primary"]["rows"] == SOURCES["2025"].rows
    assert roles["primary"]["sha256"] == SOURCES["2025"].sha256
    assert roles["validation"]["sha256"] == SOURCES["2026"].sha256
    pairs = {
        p["primary_column"]: p["validation_column"]
        for p in roles["validation"]["harmonisation"]["pairs"]
    }
    assert pairs["RemoteWork"] == "WorkSetting"
    assert snap.split["kind"] in ("two_way", "three_way") and len(snap.split["mask_digest"]) == 64
    columns = {row["column"] for row in snap.dictionary}
    assert {"RemoteWork", "JobSat", "ConvertedCompYearly", "AISelect"} <= columns


def test_the_committed_hypothesis_set_is_what_the_builder_makes_and_names_snapshot_columns():
    data = json.loads((FIXTURE.parent / "hypothesis_set.json").read_text(encoding="utf-8"))
    built = HypothesisSet.model_validate(hypothesis_set())
    assert HypothesisSet.model_validate(data) == built
    snapshot = json.loads(FIXTURE.read_text(encoding="utf-8"))
    columns = {row["column"] for row in snapshot["dictionary"]}
    for h in built.hypotheses:
        assert set(h.variables) <= columns, h.claim_key
    assert [h.primary for h in built.hypotheses] == [True, False, False]


def test_the_committed_lock_pins_the_committed_plan_its_inputs_and_its_golden_outputs():
    def load(name: str) -> dict:
        return json.loads((FIXTURE.parent / name).read_text(encoding="utf-8"))

    plan = AnalysisPlan.model_validate(load("analysis_plan.json"))
    lock = Lock.model_validate(load("lock.json"))
    snapshot = DatasetSnapshot.model_validate(load("dataset_snapshot.json"))
    hypotheses = HypothesisSet.model_validate(load("hypothesis_set.json"))
    assert lock.spec_hash == lock.pinned[plan.id] == content_hash(plan)
    assert plan.pinned == {
        snapshot.id: content_hash(snapshot),
        hypotheses.id: content_hash(hypotheses),
    }
    assert lock.snapshot_version == snapshot.version
    assert lock.split_digest == snapshot.split["mask_digest"]
    diagnosis = plan.design_diagnosis["hypotheses"]
    goldens = [diagnosis[h["id"]]["golden"]["sha256"] for h in plan.hypotheses]
    assert lock.golden_outputs_hash == hashlib.sha256("\n".join(goldens).encode()).hexdigest()
