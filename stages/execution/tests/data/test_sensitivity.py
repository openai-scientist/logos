"""The facts about missing data that go beyond complete cases: how the incomplete rows differ from
the complete ones on the covariates, and the sensitivity analysis by multiple imputation with a
delta adjustment. The numbers of the imputation are checked against R ``mice`` in the tests of
``logos_tables``; here the flow around it is checked."""

import json

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import SurveyDesign
from logos_tables import firewall

from logos_execution.data.dryrun import dry_run
from logos_execution.data.missingness import (
    FAMILY_GAP,
    SHIFTED_WHO,
    SURVEY_GAP,
    limitation_of,
    sensitivity_result,
)
from tests.data.builders import card, program, survey, survey_card, variable

PLANTED = 7777.7777
LIMITS = dict(share_at=0.05, imputations=10, deltas=[-1.0, -0.5, 0.5, 1.0], min_cell=5)


def _fact(frame: pd.DataFrame, **changes) -> dict:
    report = dry_run(
        program(**changes), survey_card(), frame, np.ones(len(frame), dtype=bool), 1, 5, 800
    )
    return report["missingness"]


def _variable(fact: dict, name: str) -> dict:
    return next(v for v in fact["variables"] if v["variable"] == name)


# -- complete rows against incomplete rows -----------------------------------------------------


def test_rows_missing_the_outcome_differ_on_a_covariate_when_missingness_follows_it():
    frame = survey(n=3000, effect=0.0)
    frame.loc[frame.index[frame["age"] > 0.5], "y"] = np.nan  # the outcome of older people
    fact = _fact(frame, covariates=["age", "site"])["complete_vs_incomplete"]
    assert fact["differs"] == ["age"]
    assert _variable(fact, "age")["gap"] > 1.0
    assert _variable(fact, "site")["gap"] < 0.1
    assert _variable(fact, "group")["kind"] == "categorical"


def test_a_sentence_names_the_covariates_that_differ_and_none_when_they_do_not():
    frame = survey(n=3000)
    frame.loc[frame.index[::10], "y"] = np.nan  # missing whatever the covariates are
    fact = _fact(frame, covariates=["age", "site"])
    assert fact["complete_vs_incomplete"]["differs"] == []
    assert fact["covariate_sentence"] is None
    frame.loc[frame.index[frame["site"] == "n"], "y"] = np.nan
    fact = _fact(frame, covariates=["age", "site"])
    assert fact["complete_vs_incomplete"]["differs"] == ["site"]
    assert "'site'" in fact["covariate_sentence"]
    assert "cannot tell whether the outcome" in fact["covariate_sentence"]


def test_the_outcome_is_not_compared_and_a_small_group_hides_its_gap():
    frame = survey(n=400)
    frame.loc[frame.index[:3], "y"] = np.nan
    fact = _fact(frame, covariates=["age"])["complete_vs_incomplete"]
    assert {v["variable"] for v in fact["variables"]} == {"group", "age"}
    assert fact["incomplete_rows"] == "<5"
    assert _variable(fact, "age")["gap"] is None
    assert _variable(fact, "age")["differs"] is False


# -- the sensitivity analysis -------------------------------------------------------------------


def _incomplete(n: int = 1500, share: float = 0.3) -> pd.DataFrame:
    """Outcome missing at random given age and group: older people and group b are more often
    missing, so a shift of the imputed outcome moves the difference between the groups."""
    frame = survey(n=n, effect=0.5)
    logit = np.log(share / (1 - share)) + 1.5 * frame["age"] + 1.5 * (frame["group"] == "b")
    chance = 1 / (1 + np.exp(-logit))
    frame.loc[np.random.default_rng(9).random(n) < chance, "y"] = np.nan
    return frame


def _sensitivity(frame: pd.DataFrame, this=None, seed: int = 4, limits=None, **changes) -> dict:
    fields = {"covariates": ["age"], "sesoi": 0.2} | changes
    return sensitivity_result(
        program(**fields),
        this or survey_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        seed,
        **(LIMITS | (limits or {})),
    )


def test_a_complete_table_needs_no_sensitivity_analysis():
    result = _sensitivity(survey(n=800))
    assert result["status"] == "not_needed"
    assert result["incomplete_share"] == 0.0
    assert result["limitation"] is None


def test_the_share_of_incomplete_rows_must_pass_the_setting():
    frame = survey(n=1000)
    frame.loc[frame.index[:50], "y"] = np.nan  # exactly 5%
    assert _sensitivity(frame)["status"] == "not_needed"
    assert _sensitivity(frame, limits={"share_at": 0.04})["status"] == "done"


def test_the_pooled_grid_sits_beside_the_complete_case_estimate_and_moves_with_the_shift():
    result = _sensitivity(_incomplete())
    assert result["status"] == "done"
    assert result["gap"] is None
    assert [row["delta_sd"] for row in result["grid"]] == [0.0, -1.0, -0.5, 0.5, 1.0]
    by_shift = {row["delta_sd"]: row["estimate"] for row in result["grid"]}
    assert by_shift[-1.0] < by_shift[-0.5] < by_shift[0.0] < by_shift[0.5] < by_shift[1.0]
    assert result["complete_case"]["estimate"] != by_shift[0.0]
    assert result["grid"][1]["delta"] == pytest.approx(-result["outcome_sd"])


def test_a_tipping_point_inside_the_grid_is_a_limitation_that_names_the_shift():
    result = _sensitivity(_incomplete())
    assert result["estimate_reaches_sesoi"] is True
    # the shift moves group b only, so it tips the contrast at half the shift a common shift
    # needed on this table (-1)
    assert result["shift"] == "by_exposure"
    assert result["tipping_point_sd"] == -0.5
    assert f"when {SHIFTED_WHO} are shifted by -0.5 standard deviations" in result["limitation"]
    assert limitation_of({"sensitivity": result}) == result["limitation"]


def test_a_grid_that_never_crosses_the_sesoi_leaves_no_limitation():
    result = _sensitivity(_incomplete(), limits={"deltas": [-0.05, 0.05]})
    assert result["status"] == "done"
    assert result["tipping_point_sd"] is None
    assert result["limitation"] is None


def test_a_plan_without_a_sesoi_has_a_gap_and_no_tipping_point():
    result = _sensitivity(_incomplete(), sesoi=None)
    assert result["status"] == "done"
    assert result["tipping_point_sd"] is None
    assert "no smallest effect of interest" in result["gap"]
    assert result["limitation"] is None


def test_the_same_seed_gives_the_same_result_and_another_seed_another():
    frame = _incomplete()
    assert _sensitivity(frame, seed=4) == _sensitivity(frame, seed=4)
    assert _sensitivity(frame, seed=5)["grid"] != _sensitivity(frame, seed=4)["grid"]


def test_a_family_the_imputation_cannot_serve_is_a_gap_without_a_grade_cost():
    result = _sensitivity(_incomplete(), family="mean_difference")
    assert result["status"] == "gap"
    assert result["gap"] == FAMILY_GAP
    assert result["limitation"] is None
    assert "grid" not in result


def test_a_survey_design_is_a_gap_whatever_the_family():
    frame = _incomplete()
    frame["w"] = 1.0
    this = card(*survey_card().variables, variable("w", 4, "scale")).model_copy(
        update={"design": SurveyDesign(weight="w")}
    )
    result = _sensitivity(frame, this=this)
    assert result["status"] == "gap"
    assert result["gap"] == SURVEY_GAP
    assert result["limitation"] is None


def test_a_categorical_variable_with_missing_values_is_a_gap_without_a_grade_cost():
    frame = _incomplete()
    frame.loc[frame.index[:100], "site"] = np.nan
    result = _sensitivity(frame, covariates=["age", "site"])
    assert result["status"] == "gap"
    assert "categorical_missing" in result["gap"]
    assert result["limitation"] is None


def test_an_imputation_that_cannot_run_is_a_gap_and_a_limitation():
    result = _sensitivity(_incomplete(n=200, share=0.6), limits={"min_cell": 1000})
    assert result["status"] == "gap"
    assert "too_few_rows" in result["gap"]
    assert result["limitation"] == result["gap"]


def test_the_result_holds_no_cell_of_the_table_and_the_matcher_finds_one_when_planted():
    frame = _incomplete()
    frame.loc[frame.index[-1], "y"] = PLANTED
    needle = str(PLANTED)
    assert needle in frame.to_json()  # the matcher finds the value where it is
    text = json.dumps(_sensitivity(frame))
    assert "7777" not in text
    assert needle in text + needle  # the same matcher finds it when it is present


def test_an_imputed_answer_that_holds_a_cell_is_a_gap_and_a_limitation_without_the_cell(
    monkeypatch,
):
    token = "Zq7-cell-token-4417"
    real = firewall._UNLISTED["impute_sensitivity"]

    raw: list[dict] = []

    def leaking(frame, args):
        found = real(frame, args)
        raw.append({"imputed": {**found["imputed"], "first": token}})
        return raw[-1]

    frame = _incomplete()
    clean = _sensitivity(frame)
    assert clean["status"] == "done"
    monkeypatch.setitem(firewall._UNLISTED, "impute_sensitivity", leaking)
    result = _sensitivity(frame)
    # positive control: the token is in the raw answer of the operation
    assert token in json.dumps(raw)
    assert result["status"] == "gap"
    assert "withheld" in result["gap"] and result["limitation"] == result["gap"]
    assert "grid" not in result
    assert token not in json.dumps(result)
