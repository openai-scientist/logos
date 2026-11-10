import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables.firewall import WITHHELD, screened_call
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.screening import CHECKS, screening
from logos_tables.screening import registry as registry_module
from logos_tables.screening.model import Check, Hit
from tests.screening_args import build

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "screening_reference.json").read_text(encoding="utf-8")
)
AIR = pd.DataFrame(REFERENCE["airquality"]).astype(float)


def args(**more) -> dict:
    return build(**{"numeric": [str(c) for c in AIR.columns], **more})


def found(frame: pd.DataFrame, call_args: dict, check_id: str) -> list[dict]:
    answer = screening(frame, call_args)["screening"]
    return [f for f in answer["findings"] if f["check_id"] == check_id]


def test_every_check_has_a_unique_id_and_a_known_category_and_severity():
    ids = [c.id for c in CHECKS]
    assert len(ids) == len(set(ids))
    assert {c.category for c in CHECKS} <= {"conformance", "completeness", "plausibility"}
    assert {c.severity for c in CHECKS} <= {"major", "minor"}


def test_the_missing_share_of_each_column_matches_r():
    hits = {f["columns"][0]: f for f in found(AIR, args(), "value_completeness")}
    assert set(hits) == {"Ozone", "Solar.R"}
    for name, hit in hits.items():
        assert hit["statistic"]["value"] == pytest.approx(
            REFERENCE["value_completeness"][name], abs=1e-6
        )
    assert hits["Ozone"]["counts"] == {"n_missing": 37, "n_rows": 153}
    assert hits["Ozone"]["category"] == "completeness"


def test_a_column_below_the_threshold_is_not_reported_and_a_small_count_is_hidden():
    assert found(AIR, args(missing_share_max=0.25), "value_completeness") == []
    # positive control: Ozone is reported just below its own share, and Solar.R has 7 missing
    assert found(AIR, args(missing_share_max=0.24), "value_completeness")
    hits = found(AIR, args(min_cell=8), "value_completeness")
    solar = next(h for h in hits if h["columns"] == ["Solar.R"])
    assert solar["counts"]["n_missing"] is None
    assert solar["statistic"]["value"] == pytest.approx(8 / 153, abs=1e-6)


def test_a_column_that_is_almost_all_missing_does_not_give_away_its_few_filled_rows():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, *[np.nan] * 497]})
    (hit,) = found(frame, build(numeric=["x"], min_cell=5), "value_completeness")
    assert hit["counts"] == {"n_missing": None, "n_rows": 500}
    assert hit["statistic"]["value"] == pytest.approx(495 / 500, abs=1e-6)
    wide = pd.DataFrame({"x": [*range(50), *[np.nan] * 450]}, dtype=float)
    (control,) = found(wide, build(numeric=["x"], min_cell=5), "value_completeness")
    assert control["counts"] == {"n_missing": 450, "n_rows": 500}  # positive control


def test_leakage_reports_a_column_at_the_association_r_gives():
    spearman = REFERENCE["temp_ozone_spearman"]
    frame = AIR[["Ozone", "Temp"]]
    call = args(numeric=["Ozone", "Temp"], outcomes=["Ozone"])
    assert found(frame, {**call, "leakage_association": spearman - 1e-6}, "leakage")[0][
        "columns"
    ] == ["Ozone", "Temp"]
    assert found(frame, {**call, "leakage_association": spearman + 1e-6}, "leakage") == []


def _seen_by_a_check(monkeypatch, reads_outcome: bool, frame: pd.DataFrame, call: dict):
    seen = {}

    def spy(table):
        seen["frame"] = table.frame.copy()
        seen["numeric"] = table.numeric
        return [Hit(["x"], {})]

    check = Check("spy", "plausibility", "minor", spy, reads_outcome=reads_outcome)
    monkeypatch.setattr(registry_module, "CHECKS", (check,))
    screening(frame, call)
    return seen


def test_only_a_check_that_declares_it_sees_the_values_of_an_outcome(monkeypatch):
    rng = np.random.default_rng(3)
    y = rng.normal(size=60)
    y[:5] = np.nan
    frame = pd.DataFrame({"x": rng.normal(size=60), "y": y})
    call = args(numeric=["x", "y"], outcomes=["y"])

    blind = _seen_by_a_check(monkeypatch, False, frame, call)
    assert set(blind["frame"]["y"].dropna()) == {1.0}
    assert blind["frame"]["y"].isna().sum() == 5  # the mask of the outcome is still there
    assert blind["numeric"] == ["x"]

    # positive control: the same call given to a check that declares it shows the values
    seeing = _seen_by_a_check(monkeypatch, True, frame, call)
    assert seeing["frame"]["y"].nunique() > 1


def test_every_blind_check_answers_the_same_when_the_outcome_values_change():
    rng = np.random.default_rng(5)
    y = rng.normal(size=120)
    y[:30] = np.nan
    frame = pd.DataFrame({"x": rng.normal(size=120), "y": y})
    other = frame.assign(y=frame["y"] * -7 + 3)
    call = args(numeric=["x", "y"], outcomes=["y"], leakage_association=0.5)
    blind = [c.id for c in CHECKS if not c.reads_outcome and not c.own_column]
    assert blind

    def blind_part(table):
        answer = screening(table, call)["screening"]
        return [f for f in answer["findings"] if f["check_id"] in blind]

    assert blind_part(frame) == blind_part(other)


def test_the_leakage_check_does_read_the_outcome():
    x = np.arange(200.0)
    frame = pd.DataFrame({"x": x, "y": x * 2 + 1})
    call = args(numeric=["x", "y"], outcomes=["y"])
    assert found(frame, call, "leakage")
    rng = np.random.default_rng(1)
    assert found(frame.assign(y=rng.normal(size=200)), call, "leakage") == []


def test_an_unknown_column_is_an_error():
    assert screening(AIR, args(outcomes=["zz"])) == {"error": UNKNOWN_COLUMN}


def test_an_answer_passes_the_output_firewall_and_a_foreign_word_is_stopped(monkeypatch):
    call = args(outcomes=["Ozone"], leakage_association=0.5)
    answer = screened_call(AIR, "screening", call)
    assert answer == screening(AIR, call)
    assert answer["screening"]["findings"]

    def leaky(table):
        return [Hit(["Zq7-cell-token"], {})]

    monkeypatch.setattr(
        registry_module, "CHECKS", (Check("value_completeness", "completeness", "minor", leaky),)
    )
    # positive control: the raw answer holds the foreign string, so the error below means a stop
    assert "Zq7-cell-token" in json.dumps(screening(AIR, call))
    assert screened_call(AIR, "screening", call) == {"error": WITHHELD}
