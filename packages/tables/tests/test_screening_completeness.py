import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from logos_tables.screening.completeness import _read, _scored_all, little_statistic
from tests.screening_args import build

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "screening_reference.json").read_text(encoding="utf-8")
)
AIR = pd.DataFrame(REFERENCE["airquality"]).astype(float)
MODEL = REFERENCE["missing_model"]
MODEL_TABLE = pd.DataFrame(MODEL["table"]).astype({"y": float, "x": float, "noise": float})


@pytest.fixture
def screening_args():
    return build


def hits(frame, call, check_id):
    answer = screening(frame, call)["screening"]
    return [f for f in answer["findings"] if f["check_id"] == check_id]


def test_little_matches_the_published_naniar_result_for_airquality():
    # https://naniar.njtierney.com/reference/mcar_test.html: 35.1, df 14, p 0.00142, 4 patterns
    statistic, df, p_value, patterns = little_statistic(AIR.to_numpy())
    assert round(statistic, 1) == 35.1
    assert df == 14
    assert p_value == pytest.approx(0.00142, abs=5e-6)
    assert patterns == 4


def test_the_patterns_and_the_overlap_of_airquality_match_r(screening_args):
    call = screening_args(
        numeric=list(AIR.columns), min_cell=2, missing_pattern_share=0.01, co_missing_jaccard=0.01
    )
    [pattern] = hits(AIR, call, "missing_pattern")
    assert pattern["columns"] == ["Ozone", "Solar.R"]
    assert pattern["counts"] == {"n_pattern": REFERENCE["pattern_both"], "n_rows": 153}
    [pair] = hits(AIR, call, "co_missing")
    assert pair["columns"] == ["Ozone", "Solar.R"]
    assert pair["statistic"]["value"] == pytest.approx(REFERENCE["jaccard"], abs=1e-6)


def _model_call(screening_args, **more):
    return screening_args(numeric=["y", "x", "noise"], **more)


def _score(missing, cells):
    return _scored_all(missing.reshape(-1, 1), *_read(cells))[0]


def test_the_score_tests_match_rao_of_r():
    missing = MODEL_TABLE["y"].isna().to_numpy()
    numeric = _score(missing, MODEL_TABLE[["x"]])
    assert numeric[0] == pytest.approx(MODEL["rao_x"], rel=1e-6) and numeric[1] == 1
    dummies = pd.get_dummies(MODEL_TABLE["g"], dtype=float).iloc[:, 1:]
    categorical = _score(missing, dummies)
    assert categorical[0] == pytest.approx(MODEL["rao_g"], rel=1e-6) and categorical[1] == 2


def test_the_model_of_the_missing_indicator_matches_glm_of_r(screening_args):
    [hit] = hits(MODEL_TABLE, _model_call(screening_args), "missing_model")
    assert hit["columns"][0] == "y" and set(hit["columns"][1:]) == {"x", "g"}
    assert hit["statistic"]["value"] == pytest.approx(MODEL["auc"], abs=1e-5)
    assert hit["statistic"]["df"] == MODEL["df"]
    assert hit["statistic"]["p_value"] == pytest.approx(MODEL["p_value"], abs=1e-5)
    assert hit["counts"]["n_missing"] == MODEL["n_missing"]


def test_the_values_of_an_outcome_explain_nothing_and_its_mask_can_be_explained(screening_args):
    rng = np.random.default_rng(9)
    n = 800
    y = rng.normal(size=n)
    x = rng.normal(size=n)
    frame = pd.DataFrame({"y": y, "x": x, "z": rng.normal(size=n)})
    frame.loc[y > 0.3, "z"] = np.nan  # z is missing where the outcome is large
    frame.loc[(x > 0.8) & (y < 0), "y"] = np.nan  # the outcome is missing where x is large
    numeric = ["y", "x", "z"]

    blind = hits(frame, screening_args(numeric=numeric, outcomes=["y"]), "missing_model")
    assert not any("y" in f["columns"][1:] for f in blind)
    assert any(f["columns"][0] == "y" and "x" in f["columns"][1:] for f in blind)

    # positive control: without the outcome rule the values of y do explain the cells of z
    open_view = hits(frame, screening_args(numeric=numeric), "missing_model")
    assert any(f["columns"][0] == "z" and "y" in f["columns"][1:] for f in open_view)


def test_the_answer_passes_the_output_firewall(screening_args):
    call = screening_args(
        numeric=list(AIR.columns),
        min_cell=2,
        mcar_alpha=0.01,
        missing_pattern_share=0.01,
        co_missing_jaccard=0.01,
    )
    answer = screened_call(AIR, "screening", call)
    assert answer == screening(AIR, call)
    assert {f["check_id"] for f in answer["screening"]["findings"]} >= {
        "little_mcar",
        "missing_pattern",
        "co_missing",
    }


def test_little_statistic_keeps_the_values_it_had_before_its_index_grids_were_built_once():
    from logos_tables.screening.completeness import little_statistic

    rng = np.random.default_rng(7)
    x = rng.normal(size=(400, 6))
    x[rng.random((400, 6)) < 0.15] = np.nan
    statistic, df, p, patterns = little_statistic(x)
    # the numbers the code gave before the grids were cached; the floats may differ in the last bit
    # between BLAS builds (seen on Apple Silicon), so they are compared to 1e-12
    assert (df, patterns) == (120, 33)
    assert statistic == pytest.approx(115.11299724831592, rel=1e-12)
    assert p == pytest.approx(0.6089731650463178, rel=1e-12)
