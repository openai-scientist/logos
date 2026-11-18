"""A role that removes a column from the screens is code's or the researcher's to give: the model
cannot type key, exposure, outcome or filter into the dictionary."""

import numpy as np
import pandas as pd
import pytest

from tests.fixtures import pair
from tests.support import as_researcher, call, mapped, meanings, one_row, prepared


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    return ctx, ws


def _role(ws, column):
    return next(r for r in ws.get("dictionary") if r["column"] == column)["role"]


def test_the_model_cannot_make_a_repeated_column_a_key(state):
    ctx, ws = state
    refused = one_row(ctx, ws, column="Employment", role="key")
    assert "found no identifier" in refused["error"]
    assert _role(ws, "Employment") != "key"
    assert one_row(ctx, ws, column="ResponseId", role="key")[
        "ok"
    ]  # positive control: an identifier
    with as_researcher():
        assert one_row(ctx, ws, column="Employment", role="key")["ok"]
    assert _role(ws, "Employment") == "key"


@pytest.mark.parametrize("role", ["exposure", "outcome", "filter"])
def test_the_dictionary_does_not_take_a_role_that_only_the_question_map_gives(state, role):
    ctx, ws = state
    refused = one_row(ctx, ws, column="YearsCode", role=role)
    assert "question map" in refused["error"]
    assert _role(ws, "YearsCode") != role
    assert one_row(ctx, ws, column="YearsCode", role="covariate")["ok"]


def test_a_column_the_model_called_a_key_still_has_its_leakage_flag(tmp_path):
    frame = pair.primary_frame().copy()
    rng = np.random.default_rng(2)
    frame["SatPct"] = pd.to_numeric(frame.JobSat, errors="coerce") * 10 + rng.normal(
        0, 0.01, len(frame)
    )
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode(), fresh=True)
    meanings(ws)
    one_row(ctx, ws, column="SatPct", role="key", meaning="an internal number")
    mapped(ctx, ws, fresh=True)  # the flags read the exploration rows, so a split comes first
    flags = call(ctx, ws, "define_outcome", column="JobSat")["leakage_flags"]
    assert [f["column"] for f in flags] == ["SatPct"]


def test_a_text_column_does_not_become_a_date_unless_the_profile_read_dates(tmp_path):
    frame = pair.primary_frame().copy()
    frame["Joined"] = pd.date_range("2020-01-01", periods=len(frame)).strftime("%Y-%m-%d")
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode(), fresh=True)
    meanings(ws)
    assert "not read as dates" in one_row(ctx, ws, column="Education", type="date")["error"]
    # positive control: the profile read dates in Joined, so the type is accepted
    assert one_row(ctx, ws, column="Joined", type="date")["ok"]


def test_a_step_that_drops_rows_is_refused_and_leaves_the_recipe_alone(state):
    ctx, ws = state
    refused = call(
        ctx, ws, "write_recipe_step", kind="drop_duplicates", column="ResponseId", cites="x"
    )
    assert "error" in refused
    assert not (ws.get("cleaning_recipe") or {}).get("steps")


def test_the_role_of_a_question_column_is_not_changed_by_the_dictionary(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    assert _role(ws, "JobSat") == "outcome"
    refused = one_row(ctx, ws, column="JobSat", role="covariate")
    assert "question map" in refused["error"]
    assert _role(ws, "JobSat") == "outcome"
    # positive control: a column outside the question map takes a role
    assert one_row(ctx, ws, column="YearsCode", role="covariate")["ok"]


def test_the_statements_that_speak_for_the_researcher_wait_for_the_researcher(state):
    ctx, ws = state
    calls = [
        ("confirm_key_meaning", {"column": "ResponseId"}),
        ("set_survey_design", {"column": "Pay", "role": "weight"}),
    ]
    for name, args in calls:
        assert call(ctx, ws, name, **args)["confirmed"] is False
    assert (
        next(r for r in ws.get("dictionary") if r["column"] == "ResponseId")["key_confirmed"]
        is False
    )
    assert not (ws.get("survey_design") or {}).get("answers")
    with as_researcher():  # positive control: the researcher's answer is written
        for name, args in calls:
            assert call(ctx, ws, name, **args)["ok"]
    assert ws.get("survey_design")["answers"] == {"Pay": "weight"}
