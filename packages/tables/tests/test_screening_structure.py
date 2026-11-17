import json
from pathlib import Path

import pandas as pd
import pytest

from logos_tables.collinearity import VIF_CAP
from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from logos_tables.screening.structure import ks_two_sample
from tests.screening_args import build

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "screening_reference.json").read_text(encoding="utf-8")
)["structure"]
CLUSTER = pd.DataFrame(REFERENCE["cluster"]["table"])
DRIFT = pd.DataFrame(REFERENCE["drift"]["table"])
LINEAR = pd.DataFrame(REFERENCE["linear"]["table"]).astype(float)
TREATED = pd.DataFrame(REFERENCE["positivity"]["table"]).astype(float)


def findings(frame, check_id, **more):
    answer = screening(frame, build(**more))["screening"]
    return [f for f in answer["findings"] if f["check_id"] == check_id]


def not_applicable(frame, check_id, **more):
    answer = screening(frame, build(**more))["screening"]
    return [s for s in answer["not_applicable"] if s["check_id"] == check_id]


def test_the_icc_of_a_column_repeated_within_units_matches_anova_in_r():
    numeric = ["clustered", "free", "attribute"]
    [hit] = findings(CLUSTER, "cluster_icc", numeric=numeric, identifiers=["unit"])
    assert hit["columns"] == ["unit", "clustered"]  # the attribute is one value per unit
    assert hit["statistic"]["value"] == pytest.approx(REFERENCE["cluster"]["icc"], abs=1e-6)
    assert hit["counts"] == {"n_units": 80, "n_rows": 400}


def test_the_ks_distance_and_p_value_match_r():
    held = DRIFT["shifted"].to_numpy(dtype=float)
    size = REFERENCE["drift"]["size"]
    distance, p_value = ks_two_sample(held[:size], held[-size:])
    assert distance == pytest.approx(REFERENCE["drift"]["ks_d"], abs=1e-9)
    assert p_value == pytest.approx(REFERENCE["drift"]["ks_p"], rel=1e-6)


def test_the_vif_of_a_near_combination_matches_r_and_an_exact_one_reaches_the_cap():
    numeric = ["a", "b", "near"]
    [hit] = findings(
        LINEAR, "linear_combination", numeric=numeric, linear_vif=REFERENCE["linear"]["vif"] - 1
    )
    assert "near" in hit["columns"]
    assert hit["statistic"]["value"] == pytest.approx(REFERENCE["linear"]["vif"], rel=1e-4)
    exact = LINEAR.assign(near=LINEAR["a"] + LINEAR["b"])
    [hit] = findings(exact, "linear_combination", numeric=numeric, linear_vif=VIF_CAP)
    assert set(hit["columns"]) == set(numeric)
    # positive control: two free columns reproduce nothing
    assert findings(LINEAR, "linear_combination", numeric=["a", "b"], linear_vif=10.0) == []


def pair(exposure, covariates):
    return {"exposure": exposure, "covariates": covariates}


def test_the_rows_outside_the_positivity_bound_match_glm_of_r():
    numeric = ["strong", "weak", "x"]
    [hit] = findings(TREATED, "positivity", numeric=numeric, positivity=[pair("strong", ["x"])])
    assert hit["columns"] == ["strong", "x"]
    assert hit["counts"]["n_outside"] == REFERENCE["positivity"]["outside"]
    assert hit["statistic"]["value"] == pytest.approx(REFERENCE["positivity"]["share"], abs=1e-6)
    # positive control: an exposure the covariate barely moves has every row inside
    assert findings(TREATED, "positivity", numeric=numeric, positivity=[pair("weak", ["x"])]) == []


def test_positivity_reads_no_outcome_and_says_so():
    numeric = ["strong", "x"]
    [skip] = not_applicable(
        TREATED,
        "positivity",
        numeric=numeric,
        outcomes=["strong"],
        positivity=[pair("strong", ["x"])],
    )
    assert skip["reason"] == "not_measured"
    [skip] = not_applicable(
        TREATED, "positivity", numeric=numeric, outcomes=["x"], positivity=[pair("strong", ["x"])]
    )
    assert skip["reason"] == "no_covariates"


def test_the_answer_passes_the_output_firewall():
    args = build(numeric=["strong", "weak", "x"], positivity=[pair("strong", ["x"])])
    seen = screened_call(TREATED, "screening", args)
    assert seen == screening(TREATED, args)
    assert "positivity" in {f["check_id"] for f in seen["screening"]["findings"]}
